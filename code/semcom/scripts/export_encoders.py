"""Export frozen encoders to ONNX for Abishek's Pi profiling (placeholder or trained weights)."""
import sys, os, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from models import ENCODERS
for name, cls in ENCODERS.items():
    m = cls().eval(); ck = f"checkpoints/encoder_{name}_v1.pt"
    if os.path.exists(ck): m.load_state_dict(torch.load(ck, map_location="cpu"))
    torch.onnx.export(m, torch.randn(1, 3, 32, 32), f"checkpoints/encoder_{name}_v1.onnx",
                      input_names=["image"], output_names=["latent"], opset_version=13)
    print("exported", name)
