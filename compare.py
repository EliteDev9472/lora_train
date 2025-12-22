#!/usr/bin/env python
import torch
from transformers import AutoModelForCausalLM
orig = AutoModelForCausalLM.from_pretrained("../models/base/Affine-Miller777").cuda().eval()
new  = AutoModelForCausalLM.from_pretrained("./models_improved").cuda().eval()
total = 0.0
for (n1,p1),(n2,p2) in zip(orig.state_dict().items(), new.state_dict().items()):
    if p1.dtype in (torch.float16, torch.bfloat16, torch.float32):
        total += torch.norm((p2 - p1).float()).item()
print("Total L2 diff:", total)