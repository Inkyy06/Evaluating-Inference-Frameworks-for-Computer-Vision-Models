import torch
import time
import numpy as np
from torchvision.models import resnet50, ResNet50_Weights


# Choose a device
device = torch.device("cpu")
print("Device: ", device)

batch_size = 1

# Files used by ONNXRuntime_Inference.py
model_file = "resnet50.onnx"
input_file = "onnx_input.npy"
reference_file = "onnx_reference_output.npy"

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

# Export the model to an ONNX file (structure and weights in one file)
torch.onnx.export(model, (x,), model_file, dynamo=True, external_data=False)
print("Export done")

# Total build time (load and export)
build_ms = (time.perf_counter() - build_start) * 1000

# Save the input and PyTorch's output, so the inference script can check correctness
np.save(input_file, x.numpy())
with torch.no_grad():
    np.save(reference_file, model(x).numpy())

print(f"\nPyTorch: {torch.__version__}")
print(f"Batch size: {batch_size}")
print(f"Total build time: {build_ms:.2f} ms")
print(f"Saved {model_file}, {input_file} and {reference_file}")
