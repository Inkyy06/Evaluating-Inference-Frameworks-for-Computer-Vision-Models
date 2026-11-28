import torch
import time
import tvm
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program
from torchvision.models import resnet50, ResNet50_Weights


def synchronize(device):
    # Wait for pending CUDA work; do nothing on CPU and other devices.
    if device.type == "cuda":
        torch.cuda.synchronize(device)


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

# Convert to Apache TVM
tvm_module = from_exported_program(exported_program)
print("Conversion done")

# Compile for CPU
compiled = tvm.compile(tvm_module, target="llvm")
print("Compilation done")

# Run
vm = relax.VirtualMachine(compiled, tvm.cpu())
tvm_input = tvm.runtime.tensor(x.numpy())
output = vm["main"](tvm_input)
print("Output Size: ", output[0].numpy().shape)


# Compare with pytorch
with torch.no_grad():
    pytorch_output = model(x)

difference = abs(pytorch_output.numpy() - output[0].numpy()).max()
print("Max difference vs PyTorch: ", difference)
