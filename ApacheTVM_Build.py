import csv
import datetime
import time
from pathlib import Path

import numpy as np
import torch
import tvm
from torchvision.models import resnet50, ResNet50_Weights
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program
from tvm.target import codegen

import bench_utils as bu

args = bu.parse_args("Apache TVM build: export, convert, tune, compile and save the model")
bu.ARTIFACTS.mkdir(exist_ok=True)

# Separate files and tuning results for every device and batch size,
# since tuning results only fit the exact hardware and input shape
tag = f"{args.device}_bs{args.batch_size}"
model_file = bu.ARTIFACTS / f"tvm_{tag}.so"
tuning_dir = Path("tuning_logs") / tag

# Target hardware
if args.device == "cuda":
    target = tvm.target.Target("nvidia/nvidia-v100", host="llvm")
else:
    target = tvm.target.Target({"kind": "llvm", "mcpu": codegen.llvm_get_system_cpu(),
                                "num-cores": args.threads})
print("Target:", target)

# Fixed input (same seed as the other frameworks); the model is exported on CPU
torch.manual_seed(31)
x = torch.randn(args.batch_size, 3, 224, 224, dtype=torch.float32)

build_start = time.perf_counter()

model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(dtype=torch.float32)
model.eval()

# Export from PyTorch and convert to TVM
exported_program = torch.export.export(model, (x,))
tvm_module = from_exported_program(exported_program)
print("Export and conversion done")

# Tune only if there are no saved tuning results for this device and batch size
tune_start = time.perf_counter()
if (tuning_dir / "database_tuning_record.json").exists():
    tuning_trials = 0
    print("Using saved tuning results from", tuning_dir)
else:
    tuning_trials = 30 * args.trials_per_task  # enough for all tuning tasks of ResNet50
    print(f"Tuning with {args.trials_per_task} candidates per task...")

tvm_module = relax.get_pipeline("static_shape_tuning", target=target,
                                total_trials=tuning_trials,
                                max_trials_per_task=args.trials_per_task,
                                work_dir=str(tuning_dir))(tvm_module)
tuning_ms = (time.perf_counter() - tune_start) * 1000

# Compile for the target and save the compiled model
compiled = tvm.compile(tvm_module, target=target)
compiled.export_library(str(model_file))
build_ms = (time.perf_counter() - build_start) * 1000

# Save the input and the plain PyTorch output for the correctness check
np.save(bu.input_file(args.batch_size), x.numpy())
with torch.no_grad():
    np.save(bu.reference_file(args.batch_size), model(x).numpy())

print(f"\nTVM {tvm.__version__} | PyTorch {torch.__version__} | {tag}")
if tuning_trials > 0:
    print(f"Tuning time: {tuning_ms:.0f} ms")
else:
    print(f"Tuning time: N/A (saved results applied in {tuning_ms:.0f} ms)")
print(f"Total build time: {build_ms:.0f} ms")
print(f"Saved {model_file}")

# Log the build/tuning time to a separate CSV
log = Path("results/build_times.csv")
log.parent.mkdir(exist_ok=True)
new_file = not log.exists()
with log.open("a", newline="") as f:
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["framework", "device", "batch_size", "tuning_trials",
                         "trials_per_task", "tuning_ms", "build_ms", "timestamp"])
    writer.writerow(["tvm", args.device, args.batch_size, tuning_trials,
                     args.trials_per_task, round(tuning_ms), round(build_ms),
                     datetime.datetime.now().isoformat(timespec="seconds")])
