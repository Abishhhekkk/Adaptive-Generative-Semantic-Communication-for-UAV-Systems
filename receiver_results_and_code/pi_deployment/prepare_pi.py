"""Export the trained encoder/receiver pairs to ONNX and verify them."""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semantic_comm.models import make_encoder, PlainReceiver

OUT = ROOT / "checkpoints" / "pi_export"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(min(4, torch.get_num_threads()))


def export_and_check(model, example, path, input_name, output_name):
    model.eval()
    torch.onnx.export(
        model,
        (example,),
        str(path),
        input_names=[input_name],
        output_names=[output_name],
        opset_version=18,
        dynamo=True,
    )
    onnx.checker.check_model(onnx.load(str(path)))

    session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    actual = session.run(
        [output_name], {input_name: example.detach().cpu().numpy()}
    )[0]
    expected = model(example).detach().cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    print(f"Export verified: {path.name}, output shape {actual.shape}")


for variant in ("small", "full"):
    checkpoint = torch.load(
        ROOT / "checkpoints" / f"{variant}_joint.pt",
        map_location="cpu",
        weights_only=True,
    )

    encoder = make_encoder(variant, latent_dim=64)
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    export_and_check(
        encoder,
        torch.randn(1, 3, 32, 32),
        OUT / f"encoder_{variant}.onnx",
        "image",
        "latent",
    )

    receiver = PlainReceiver(latent_dim=64, num_classes=10)
    receiver.load_state_dict(checkpoint["receiver_state_dict"])
    export_and_check(
        receiver,
        torch.randn(1, 64),
        OUT / f"receiver_{variant}.onnx",
        "received",
        "logits",
    )

if (ROOT / "data" / "cifar-10-batches-bin").exists():
    from PIL import Image
    from semantic_comm.data import CLASSES, load_cifar10_arrays
    _, _, x_test, y_test = load_cifar10_arrays(ROOT / "data")
    sample, label, class_names = Image.fromarray(x_test[0]), int(y_test[0]), CLASSES
else:
    dataset = CIFAR10(ROOT / "data", train=False, download=False)
    (sample, label), class_names = dataset[0], dataset.classes
sample.save(OUT / "sample_cifar10.png")
(OUT / "sample_label.txt").write_text(
    f"{label}\n{class_names[label]}\n", encoding="utf-8"
)
print(f"Created Pi package in {OUT}")
