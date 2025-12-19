import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

# ================= CONFIG =================
BASE_MODEL = os.getenv("BASE_MODEL", "models/Affine-taichi52")
TRAIN_FILE = os.getenv("TRAIN_FILE", "train.jsonl")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./qlora_explain_mode")

MAX_LEN = 512
NUM_EPOCHS = 2
LR = 2e-4

BATCH_SIZE = 1
GRAD_ACCUM = 16
LOG_STEPS = 10

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

TARGET_MODULES = ["q_proj", "v_proj"]
# =========================================


def train():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    # ---- 4-bit config ----
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # Required for QLoRA
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )
    model.config.use_cache = False

    # ---- LoRA ----
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---- dataset ----
    dataset = load_dataset("json", data_files=TRAIN_FILE)

    def tokenize(ex):
        text = f"User: {ex['input']}\nAssistant: {ex['output']}"
        tok = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
        )
        tok["labels"] = tok["input_ids"].copy()
        return tok

    dataset = dataset.map(tokenize, remove_columns=["input", "output"])

    # ---- training ----
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        num_train_epochs=NUM_EPOCHS,
        logging_steps=LOG_STEPS,
        save_strategy="epoch",
        report_to="none",
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        data_collator=DataCollatorForLanguageModeling(
            tokenizer=tokenizer, mlm=False
        ),
    )

    trainer.train()

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)


@torch.no_grad()
def test():
    print("\n===== RUNNING TESTS =====\n")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(base, OUTPUT_DIR)
    model.eval()

    prompts = [
        "Solve the programming task below in a Python markdown code block.\n\nGiven a positive integer num represented as a string, return the integer num without trailing zeros as a string.\n \nExample 1:\n\nInput: num = \"51230100\"\nOutput: \"512301\"\nExplanation: Integer \"51230100\" has 2 trailing zeros, we remove them and return integer \"512301\".\n\nExample 2:\n\nInput: num = \"123\"\nOutput: \"123\"\nExplanation: Integer \"123\" has no trailing zeros, we return integer \"123\".\n\n \nConstraints:\n\n1 <= num.length <= 1000\nnum consists of only digits.\nnum doesn't have any leading zeros.\n\nYou will use the following starter code to write the solution to the problem and enclose your code within ```python delimiters.\n\n```python\nclass Solution:\n    def removeTrailingZeros(self, num: str) -> str:\n```",
        ]

    for p in prompts:
        inputs = tokenizer(p, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
        )
        print("-" * 60)
        print(tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    train()
    # test()
