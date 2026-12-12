import torch
import time
import tvm
import numpy as np
from pathlib import Path
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program
from torchvision.models import resnet50, ResNet50_Weights
from tvm.target import codegen


# Choose a device
device = torch.device("cpu")
print("Device: ", device)

batch_size = 1

# Set seed for fixed input
torch.manual_seed(31)

# Input for model
x = torch.randn(batch_size, 3, 224, 224,
                device = device,
                dtype = torch.float32)

build_start = time.perf_counter()

# Load resnet50 onto the selected device using float32 with pretrained(IMAGENET1K_V2) weights
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2
                 ).to(device = device, dtype = torch.float32)

# Switch the model to evaluation mode
model.eval()

# Export the program
exported_program = torch.export.export(model, (x,))
print("Export done")

# Target: this exact CPU
target = tvm.target.Target({"kind": "llvm", "mcpu": codegen.llvm_get_system_cpu(), "num-cores": 8})

# Convert to Apache TVM
tvm_module = from_exported_program(exported_program)
print("Conversion done")

tune_start = time.perf_counter()

# Check if saved results exist
tuning_trials = 0
if not Path("tuning_logs/database_tuning_record.json").exists():
    tuning_trials = 480
    print("No saved tuning results, tuning...")
else:
    print("Using saved tuning results")

# Tune
tvm_module = relax.get_pipeline("static_shape_tuning", target=target,
                                total_trials=tuning_trials, max_trials_per_task=16,
                                work_dir="tuning_logs")(tvm_module)

model_tune_ms = (time.perf_counter() - tune_start) * 1000
print("Tuning done")

# Compile for CPU
compiled = tvm.compile(tvm_module, target=target)
print("Compilation done")

# Save the compiled model as a file
compiled.export_library("resnet50_tvm.so")

# Total build time (load, export, convert, tune, compile, save)
build_ms = (time.perf_counter() - build_start) * 1000

# Save the input and PyTorch's output, so the inference script can check correctness
np.save("input.npy", x.numpy())
with torch.no_grad():
    np.save("reference_output.npy", model(x).numpy())

print(f"\nTVM: {tvm.__version__} | PyTorch: {torch.__version__}")
print(f"Batch size: {batch_size} | Tuning trials this run: {tuning_trials}")
if tuning_trials > 0:
    print(f"Tuning time: {model_tune_ms:.2f} ms")
else:
    print(f"Tuning time: N/A (saved results applied in {model_tune_ms:.2f} ms)")
print(f"Total build time: {build_ms:.2f} ms")
print("Saved resnet50_tvm.so, input.npy and reference_output.npy")
