import time
import platform
import numpy as np
import onnxruntime as ort
from pathlib import Path


# Choose a device ("cpu" or "cuda")
device = "cpu"
print("Device: ", device)

# Use a fixed number of CPU threads
num_threads = 8

batch_size = 1
warmup_runs = 10
measurement_runs = 50
energy_runs = 50

# Set the CPU package counter path for Linux CPU measurements.
rapl_zone = Path("/sys/class/powercap/intel-rapl:0")

# Set this to the physical GPU UUID for NVIDIA CUDA energy measurements.
gpu_uuid = None

# Files created by ONNXRuntime_Build.py
model_file = "resnet50.onnx"
input_file = "onnx_input.npy"
reference_file = "onnx_reference_output.npy"


def read_memory_peak():
    # Read the peak memory (RAM) of this process on Linux, in MiB
    if platform.system() != "Linux":
        return None

    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass

    return None


def measure_energy(device, run, runs, images_per_run, rapl_zone, gpu_uuid):
    # Measure the energy of the selected CPU package or NVIDIA GPU.
    if device == "cpu":
        if platform.system() != "Linux":
            return None, "CPU energy measurement requires Linux RAPL."

        counter = rapl_zone / "energy_uj"

        try:
            source = (rapl_zone / "name").read_text().strip()
            counter_range_uj = int(
                (rapl_zone / "max_energy_range_uj").read_text()
            )
            if counter_range_uj <= 0:
                raise ValueError("Invalid RAPL counter range.")

            start_uj = int(counter.read_text())
        except (OSError, ValueError) as exc:
            return None, f"RAPL start reading failed: {exc}"

        for _ in range(runs):
            run()

        try:
            end_uj = int(counter.read_text())
        except (OSError, ValueError) as exc:
            return None, f"RAPL end reading failed: {exc}"

        # Correct for wraparound if the energy used is below one full range.
        total_j = ((end_uj - start_uj) % counter_range_uj) / 1_000_000
        scope = "CPU package"

    elif device == "cuda":
        if not gpu_uuid:
            return None, "Set gpu_uuid to the UUID of the GPU running inference."

        try:
            import pynvml
        except ImportError:
            return None, "Install nvidia-ml-py for NVIDIA GPU energy measurement."

        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as exc:
            return None, f"NVML initialization failed: {exc}"

        try:
            handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
            start_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)

            # Each run waits until the GPU has finished (see run_model)
            for _ in range(runs):
                run()

            end_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        except pynvml.NVMLError as exc:
            return None, f"NVML energy reading failed: {exc}"
        finally:
            pynvml.nvmlShutdown()

        if end_mj < start_mj:
            return None, "The GPU energy counter decreased during the test."

        total_j = (end_mj - start_mj) / 1_000
        scope = "GPU device"
        source = gpu_uuid

    else:
        return None, f"Energy measurement is not supported for {device}."

    return {
        "scope": scope,
        "source": source,
        "total_j": total_j,
        "j_per_image": total_j / (runs * images_per_run),
    }, None


# Execution provider = the hardware backend ONNX Runtime runs on
if device == "cuda":
    providers = ["CUDAExecutionProvider"]
else:
    providers = ["CPUExecutionProvider"]

# Session settings: fixed thread count and all graph optimisations
options = ort.SessionOptions()
options.intra_op_num_threads = num_threads
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

# Load the input and PyTorch's output saved by the build script
x = np.load(input_file)
reference_output = np.load(reference_file)

# Memory used by Python and ONNX Runtime itself, before loading the model
baseline_mib = read_memory_peak()

load_start = time.perf_counter()

# Load the model (ONNX Runtime optimises the graph while creating the session)
session = ort.InferenceSession(model_file, options, providers=providers)

# Calculate the model's load time in miliseconds
model_load_ms = (time.perf_counter() - load_start) * 1000

# Check that ONNX Runtime really uses the requested hardware
used_provider = session.get_providers()[0]
if used_provider != providers[0]:
    print(f"WARNING: requested {providers[0]}, but ONNX Runtime uses {used_provider}")

# Keep input and output on the device between runs (like the other frameworks),
# instead of copying them to and from the GPU every run
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
binding = session.io_binding()
ort_input = ort.OrtValue.ortvalue_from_numpy(x, device, 0)
binding.bind_ortvalue_input(input_name, ort_input)
binding.bind_output(output_name, device)


def run_model():
    # Runs the model once and waits until the hardware has finished
    session.run_with_iobinding(binding)
    binding.synchronize_outputs()


# First run (also the first warm-up run)
run_model()
first_result_ms = (time.perf_counter() - load_start) * 1000

# Remaining warmup runs
for i in range(warmup_runs - 1):
    run_model()

# Store the starting time
start_time = time.perf_counter()

# Measurement runs
for i in range(measurement_runs):
    run_model()

# Calculate total measurement time
total_time_seconds = time.perf_counter() - start_time

# Read the memory peak before starting the energy test
peak_mib = read_memory_peak()

# Run the energy test separately from the speed test
energy, energy_error = measure_energy(
    device=device,
    run=run_model,
    runs=energy_runs,
    images_per_run=batch_size,
    rapl_zone=rapl_zone,
    gpu_uuid=gpu_uuid,
)

# Copy the output to the CPU to check it
output = binding.copy_outputs_to_cpu()[0]

# Average time for one batch in miliseconds
average_batch_time_ms = (total_time_seconds / measurement_runs) * 1000

# Number of images processed per second
throughput = (measurement_runs * batch_size) / total_time_seconds

# Compare with PyTorch's output
difference = np.abs(reference_output - output).max()

print(f"ONNX Runtime: {ort.__version__}")
print(f"Backend: {used_provider} | Device: {device} | Threads: {num_threads} | Dtype: {x.dtype}")
print(f"Batch size: {batch_size} | Output shape: {output.shape}")

print("\n1. Inference speed")
print(f"Average inference time: {average_batch_time_ms:.2f} ms/batch")
print(f"Throughput: {throughput:.2f} images/s")

print("\n2. Memory usage")
if peak_mib is None or baseline_mib is None:
    print("Peak process RSS: N/A")
else:
    print(f"Peak process RSS before energy test: {peak_mib:.2f} MiB")
    print(f"Memory after importing ONNX Runtime (before loading the model): {baseline_mib:.2f} MiB")
    print(f"Memory added by the model and inference: {peak_mib - baseline_mib:.2f} MiB")
print("Peak GPU memory: N/A")  # TODO: GPU memory (needs NVML, on the HPC)

print("\n3. Energy consumption")
if energy is None:
    print(f"Energy: N/A ({energy_error})")
else:
    print(f"Energy scope: {energy['scope']} ({energy['source']})")
    print(f"Energy workload: {energy_runs * batch_size} images")
    print(f"Total energy: {energy['total_j']:.3f} J")
    print(f"Energy per image: {energy['j_per_image']:.6f} J/image")

print("\n4. Model loading time")
print(f"Model load time (creating the session): {model_load_ms:.2f} ms")
print(f"Load-to-first-result: {first_result_ms:.2f} ms")

print("\nCorrectness")
print(f"Max difference vs PyTorch: {difference}")
