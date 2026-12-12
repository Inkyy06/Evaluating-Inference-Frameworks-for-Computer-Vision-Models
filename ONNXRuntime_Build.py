import csv
import datetime
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.models import resnet50, ResNet50_Weights

import bench_utils as bu

args = bu.parse_args("ONNX Runtime build: export the model to an ONNX file")
bu.ARTIFACTS.mkdir(exist_ok=True)

# The input shape (batch size) is fixed in the exported file, so one file per batch size
model_file = bu.ARTIFACTS / f"resnet50_bs{args.batch_size}.onnx"

# Fixed input (same seed as the other frameworks)
torch.manual_seed(31)
x = torch.randn(args.batch_size, 3, 224, 224, dtype=torch.float32)

build_start = time.perf_counter()

model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(dtype=torch.float32)
model.eval()

# Export to an ONNX file (structure and weights in one file)
torch.onnx.export(model, (x,), str(model_file), dynamo=True, external_data=False)
build_ms = (time.perf_counter() - build_start) * 1000

# Save the input and the plain PyTorch output for the correctness check
np.save(bu.input_file(args.batch_size), x.numpy())
with torch.no_grad():
    np.save(bu.reference_file(args.batch_size), model(x).numpy())

print(f"\nPyTorch {torch.__version__} | batch size {args.batch_size}")
print(f"Total build time: {build_ms:.0f} ms")
print(f"Saved {model_file}")

# Log the build time to a separate CSV
log = Path("results/build_times.csv")
log.parent.mkdir(exist_ok=True)
new_file = not log.exists()
with log.open("a", newline="") as f:
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["framework", "device", "batch_size", "tuning_trials",
                         "trials_per_task", "tuning_ms", "build_ms", "timestamp"])
    writer.writerow(["onnxruntime", "any", args.batch_size, "", "", "", round(build_ms),
                     datetime.datetime.now().isoformat(timespec="seconds")])
