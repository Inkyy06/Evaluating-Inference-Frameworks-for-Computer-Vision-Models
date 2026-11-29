import torch
import time
import tvm
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program
from torchvision.models import resnet50, ResNet50_Weights
from tvm.target import codegen


# Choose a device
device = torch.device("cpu")
print("Device: ", device)

batch_size = 1
warmup_runs = 10
measurement_runs = 50

# Load resnet50 onto the selected device using float32 with pretrained(IMAGENET1K_V2) weights
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2
                 ).to(device = device, dtype = torch.float32)

# Switch the model to evaluation mode
model.eval()

# Set seed for fixed input
torch.manual_seed(31)

# Input for model
x = torch.randn(batch_size, 3, 224, 224,
                device = device,
                dtype = torch.float32)

#Export the program
exported_program = torch.export.export(model, (x,))
print("Export done")   

# Target: this exact CPU
target = tvm.target.Target({"kind": "llvm", "mcpu": codegen.llvm_get_system_cpu(), "num-cores": 8})

# Convert to Apache TVM
tvm_module = from_exported_program(exported_program)
print("Conversion done")

# Tune
tvm_module = relax.get_pipeline("static_shape_tuning", target=target,
                                total_trials=480, max_trials_per_task=16,
                                work_dir="tuning_logs")(tvm_module)
print("Tuning done")

# Compile for CPU
compiled = tvm.compile(tvm_module, target=target)
print("Compilation done")

# Run
dev = tvm.cpu()
vm = relax.VirtualMachine(compiled, dev)
tvm_input = tvm.runtime.tensor(x.numpy())

# Warmup runs
for i in range(warmup_runs):

    output = vm["main"](tvm_input)

#synchronize the processes for cuda
dev.sync()

# Store the starting time
start_time = time.perf_counter()

# Measurement runs
for i in range(measurement_runs):

    output = vm["main"](tvm_input)

#synchronize the processes for cuda
dev.sync()

# Calculate total measurement time
total_time_seconds = time.perf_counter() - start_time

# Print output
print("Output Size: ", output[0].numpy().shape)

# Average time for one batch in miliseconds
average_batch_time_ms = (total_time_seconds / measurement_runs) * 1000

# Number of images processed per second
throughput = (measurement_runs * batch_size) / total_time_seconds
print(f"TVM Average Inference Time: {average_batch_time_ms:.2f} ms")
print(f"Throughput: {throughput:.2f} image/s")

# Compare with pytorch
with torch.no_grad():
    pytorch_output = model(x)

difference = abs(pytorch_output.numpy() - output[0].numpy()).max()
print("Max difference vs PyTorch: ", difference)