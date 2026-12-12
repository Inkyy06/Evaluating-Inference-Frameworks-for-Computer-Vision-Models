import platform
import time
from pathlib import Path

import torch
import torchvision
from torchvision.models import resnet50, ResNet50_Weights


def read_vmhwm_mib():
    # Read the process peak RSS (VmHWM) in MiB on Linux; return None otherwise.
    if platform.system() != "Linux":
        return None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


# Baseline memory peak right after the imports
baseline_peak_mib = read_vmhwm_mib()

# Set the thread count explicitly so it matches TVM (8 threads)
num_threads = 8
torch.set_num_threads(num_threads)


# Choose a device
device = torch.device("cpu")

batch_size = 1
warmup_runs = 10
measurement_runs = 50
energy_runs = 50

# Set the CPU package counter path for Linux CPU measurements.
rapl_zone = Path("/sys/class/powercap/intel-rapl:0")

# Set this to the physical GPU UUID for NVIDIA CUDA energy measurements.
gpu_uuid = None


def synchronize(device):
    # Wait for pending CUDA work; do nothing on CPU and other devices.
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_memory_peak(device):
    # Peak RAM usage of the process
    host_peak_mib = read_vmhwm_mib()

    # Peak VRAM usage if a GPU is used
    gpu_peak_mib = None
    if device.type == "cuda":
        gpu_peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return host_peak_mib, gpu_peak_mib


def measure_energy(device, run, runs, images_per_run, rapl_zone, gpu_uuid):
    # Measure the energy of the selected CPU package or NVIDIA GPU.
    if device.type == "cpu":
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

    elif device.type == "cuda":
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

            # Finish earlier GPU work before reading the start counter.
            synchronize(device)
            start_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)

            for _ in range(runs):
                run()

            # Wait for the measured GPU work before reading the end counter.
            synchronize(device)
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
        return None, f"Energy measurement is not supported for {device.type}."

    return {
        "scope": scope,
        "source": source,
        "total_j": total_j,
        "j_per_image": total_j / (runs * images_per_run),
    }, None


if min(batch_size, warmup_runs, measurement_runs, energy_runs) < 1:
    raise ValueError("Batch size and run counts must be at least 1.")

if device.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA was selected but is not available.")


# Set seed for fixed input
torch.manual_seed(31)

# Input for model
x = torch.randn(batch_size, 3, 224, 224,
                device=device,
                dtype=torch.float32)

synchronize(device)
load_start = time.perf_counter()

# Load resnet50 onto the selected device using float32 with pretrained(IMAGENET1K_V2) weights
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2
                 ).to(device=device, dtype=torch.float32)

# Switch the model to evaluation mode
model.eval()

synchronize(device)

# Calculate the model's load time in milliseconds
model_load_ms = (time.perf_counter() - load_start) * 1000

# Compile the model
compiled_model = torch.compile(model, backend="inductor")

with torch.inference_mode():

    # Measure time to the first result and count it as the first warmup run.
    output = compiled_model(x)
    synchronize(device)
    first_result_ms = (time.perf_counter() - load_start) * 1000

    # Warmup Runs
    for _ in range(warmup_runs - 1):
        output = compiled_model(x)

    synchronize(device)

    # Store the starting time
    start_time = time.perf_counter()

    # Measurement runs
    for _ in range(measurement_runs):
        output = compiled_model(x)

    synchronize(device)

    # Calculate total measurement time
    total_time_seconds = time.perf_counter() - start_time

    # Read the memory peaks before starting the energy test.
    host_peak_mib, gpu_peak_mib = measure_memory_peak(device)

    # Run the energy test separately from the speed test.
    energy, energy_error = measure_energy(
        device=device,
        run=lambda: compiled_model(x),
        runs=energy_runs,
        images_per_run=batch_size,
        rapl_zone=rapl_zone,
        gpu_uuid=gpu_uuid,
    )

# Average time for one batch in milliseconds
average_batch_time_ms = (total_time_seconds / measurement_runs) * 1000

# Number of images processed per second
throughput = (measurement_runs * batch_size) / total_time_seconds

print(f"PyTorch: {torch.__version__} | torchvision: {torchvision.__version__}")
print(f"Backend: inductor | Device: {device} | Dtype: {x.dtype}")
print(f"Batch size: {batch_size} | Output shape: {tuple(output.shape)}")
print(f"PyTorch intra-op threads: {torch.get_num_threads()} (requested: {num_threads})")

print("\n1. Inference speed")
print(f"Average inference time: {average_batch_time_ms:.2f} ms/batch")
print(f"Throughput: {throughput:.2f} images/s")

print("\n2. Memory usage")
if baseline_peak_mib is None:
    print("Baseline peak RSS after imports: N/A")
else:
    print(f"Baseline peak RSS after imports: {baseline_peak_mib:.2f} MiB")

if host_peak_mib is None:
    print("Peak process RSS: N/A")
else:
    print(f"Peak process RSS before energy test: {host_peak_mib:.2f} MiB")

if host_peak_mib is not None and baseline_peak_mib is not None:
    print(f"Memory added = peak - baseline: {host_peak_mib - baseline_peak_mib:.2f} MiB")
else:
    print("Memory added: N/A")

if gpu_peak_mib is None:
    print("Peak PyTorch GPU tensor memory: N/A (CUDA not used)")
else:
    print(f"Peak PyTorch GPU tensor memory: {gpu_peak_mib:.2f} MiB")

print("\n3. Energy consumption")
if energy is None:
    print(f"Energy: N/A ({energy_error})")
else:
    print(f"Energy scope: {energy['scope']} ({energy['source']})")
    print(f"Energy workload: {energy_runs * batch_size} images")
    print(f"Total energy: {energy['total_j']:.3f} J")
    print(f"Energy per image: {energy['j_per_image']:.6f} J/image")

print("\n4. Model loading time")
print(f"Model load time (excluding compilation): {model_load_ms:.2f} ms")
print(f"Load-to-first-result: {first_result_ms:.2f} ms")