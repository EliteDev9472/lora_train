import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ================= CONFIG =================
BASE_MODEL = "./models/Affine-taichi52"     # must be a FULL base model
LORA_DIR = "./qlora_explain_mode"
OUTPUT_DIR = "./merged_model"

DTYPE = torch.float16
DEVICE_MAP = "cuda" if torch.cuda.is_available() else "cpu"
# =========================================


def main():
    print(f"Loading base model on {DEVICE_MAP}...")

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=DTYPE,                  # ✅ use dtype
        device_map=DEVICE_MAP,        # ✅ valid value
        local_files_only=True,
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        local_files_only=True,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(
        model,
        LORA_DIR,
        local_files_only=True,
    )

    print("Merging LoRA into base model...")
    model = model.merge_and_unload()

    print("Saving merged model...")
    model.save_pretrained(
        OUTPUT_DIR,
        safe_serialization=True,
    )
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"\n✅ Done. Full model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
