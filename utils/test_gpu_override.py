import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"
import torch
print(f"CUDA Available with 11.0.0: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device: {torch.cuda.get_device_name(0)}")
else:
    os.environ["HSA_OVERRIDE_GFX_VERSION"] = "11.0.2"
    # Need to reload or recheck if possible, but torch initializes once.
    print("Trying with 11.0.2 would require a fresh process.")
