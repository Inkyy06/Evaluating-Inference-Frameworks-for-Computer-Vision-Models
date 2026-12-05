import torch
import time
import tvm
import platform
from pathlib import Path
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
energy_runs = 50

# Set the CPU package counter path for Linux CPU measurements.
rapl_zone = Path("/sys/class/powercap/intel-rapl:0")

# Set this to the physical GPU UUID for NVIDIA CUDA energy measurements.
gpu_uuid = None

def measure_memory_peak(device):

    host_peak_mib = None
    gpu_peak_mib = None
    
    #Checks if the device is linux
    if platform.system() == "Linux":

        #tries to get the peak memory usage(ram) data from the line "VmHWM: ..."
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    host_peak_mib = int (line.split()[1]) / 1024
                    break
                
        #if it fails returns none
        except (OSError, ValueError, IndexError):
            pass

    #reads the peak vram usage if a gpu is used
    # TODO: TVM GPU memory (needs NVML, on the HPC)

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
            dev.sync()
            start_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)

            for _ in range(runs):
                run()

            # Wait for the measured GPU work before reading the end counter.
            dev.sync()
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


# Set seed for fixed input
torch.manual_seed(31)

# Input for model
x = torch.randn(batch_size, 3, 224, 224,
                device = device,
                dtype = torch.float32)

load_start = time.perf_counter()

# Load resnet50 onto the selected device using float32 with pretrained(IMAGENET1K_V2) weights
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2
                 ).to(device = device, dtype = torch.float32)

# Switch the model to evaluation mode
model.eval()

# Calculate the model's load time in miliseconds
model_load_ms = (time.perf_counter() - load_start) * 1000

#Export the program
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

# Tune
tvm_module = relax.get_pipeline("static_shape_tuning", target=target,
                                total_trials=tuning_trials, max_trials_per_task=16,
                                work_dir="tuning_logs")(tvm_module)

print("Tuning done")
model_tune_ms = (time.perf_counter() - tune_start) * 1000

# Compile for CPU
compiled = tvm.compile(tvm_module, target=target)
print("Compilation done")

# Run
dev = tvm.cpu()
vm = relax.VirtualMachine(compiled, dev)
tvm_input = tvm.runtime.tensor(x.numpy())

output = vm["main"](tvm_input)
dev.sync()

first_result_ms = (time.perf_counter() - load_start) * 1000
if tuning_trials > 0:
    first_result_ms = first_result_ms - model_tune_ms

# Warmup runs
for i in range(warmup_runs - 1):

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

# Read the memory peak before starting the energy test
host_peak_mib, gpu_peak_mib = measure_memory_peak(device)

# Run the energy test separately from the speed test
energy, energy_error = measure_energy(
    device=device,
    run=lambda: vm["main"](tvm_input),
    runs=energy_runs,
    images_per_run=batch_size,
    rapl_zone=rapl_zone,
    gpu_uuid=gpu_uuid,
)

# Average time for one batch in miliseconds
average_batch_time_ms = (total_time_seconds / measurement_runs) * 1000

# Number of images processed per second
throughput = (measurement_runs * batch_size) / total_time_seconds

print(f"TVM: {tvm.__version__} | PyTorch: {torch.__version__}")
print(f"Backend: TVM (llvm) | Device: {device} | Dtype: {x.dtype}")
print(f"Batch size: {batch_size} | Output shape: {output[0].numpy().shape}")

print("\n1. Inference speed")
print(f"Average inference time: {average_batch_time_ms:.2f} ms/batch")
print(f"Throughput: {throughput:.2f} images/s")

print("\n2. Memory usage")
if host_peak_mib is None:
    print("Peak process RSS: N/A")
else:
    print(f"Peak process RSS before energy test: {host_peak_mib:.2f} MiB")

if gpu_peak_mib is None:
    print("Peak GPU memory: N/A")
else:
    print(f"Peak GPU memory: {gpu_peak_mib:.2f} MiB")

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
print(f"Tuning time (reported separately): {model_tune_ms:.2f} ms")
print(f"Load-to-first-result (excluding tuning): {first_result_ms:.2f} ms")

# Compare with pytorch
with torch.no_grad():
    pytorch_output = model(x)

difference = abs(pytorch_output.numpy() - output[0].numpy()).max()
print("Max difference vs PyTorch: ", difference)