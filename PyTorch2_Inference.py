import time

import torch
import torchvision
from torchvision.models import resnet50, ResNet50_Weights

import bench_utils as bu

# Baseline memory peak right after the imports
baseline_mib = bu.read_peak_rss_mib()

args = bu.parse_args("PyTorch 2 (torch.compile) inference benchmark")

# Set the thread count explicitly (same for all frameworks)
torch.set_num_threads(args.threads)

device = torch.device(args.device)
if device.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA was selected but is not available.")


def synchronize():
    # Wait for pending CUDA work; do nothing on CPU
    if device.type == "cuda":
        torch.cuda.synchronize(device)


gpu_handle, gpu_error = (None, None)
if device.type == "cuda":
    gpu_handle, gpu_error = bu.nvml_handle(args.gpu_uuid)
    if gpu_handle is None:
        print(f"WARNING: GPU memory/energy not measured ({gpu_error})")

# Set seed for fixed input (same input as the other frameworks)
torch.manual_seed(31)
x = torch.randn(args.batch_size, 3, 224, 224, device=device, dtype=torch.float32)

synchronize()
load_start = time.perf_counter()

# Load resnet50 with pretrained (IMAGENET1K_V2) weights in float32
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device=device, dtype=torch.float32)
model.eval()
synchronize()

# Model load time (excluding compilation)
model_load_ms = (time.perf_counter() - load_start) * 1000

# Compile the model (the actual compilation happens during the first run)
compiled_model = torch.compile(model, backend="inductor")

with torch.inference_mode():
    # First run (includes compilation), also the first warm-up run
    output = compiled_model(x)
    synchronize()
    first_result_ms = (time.perf_counter() - load_start) * 1000

    # Remaining warm-up runs
    for _ in range(args.warmup_runs - 1):
        output = compiled_model(x)
    synchronize()

    # Timed runs
    start_time = time.perf_counter()
    for _ in range(args.measurement_runs):
        output = compiled_model(x)
    synchronize()
    total_time_seconds = time.perf_counter() - start_time

    # Memory before the energy test
    peak_mib = bu.read_peak_rss_mib()
    gpu_mem_mib = bu.gpu_memory_mib(gpu_handle)

    # Energy test, separate from the speed test
    energy_per_image, energy_scope = bu.measure_energy(
        device=args.device,
        run=lambda: compiled_model(x),
        runs=args.energy_runs,
        images_per_run=args.batch_size,
        rapl_zone=args.rapl_zone,
        sync=synchronize,
        gpu_handle=gpu_handle,
    )

    # Correctness: compiled model vs plain (eager) PyTorch model
    max_abs_diff = (output - model(x)).abs().max().item()

bu.report({
    "framework": "pytorch2",
    "framework_version": torch.__version__,
    "device": args.device,
    "batch_size": args.batch_size,
    "threads": args.threads,
    "rep": args.rep,
    "latency_ms": total_time_seconds / args.measurement_runs * 1000,
    "throughput_ips": args.measurement_runs * args.batch_size / total_time_seconds,
    "baseline_rss_mib": baseline_mib,
    "peak_rss_mib": peak_mib,
    "added_rss_mib": None if None in (peak_mib, baseline_mib) else peak_mib - baseline_mib,
    "gpu_mem_mib": gpu_mem_mib,
    "energy_j_per_image": energy_per_image,
    "energy_scope": energy_scope,
    "model_load_ms": model_load_ms,
    "first_result_ms": first_result_ms,
    "max_abs_diff": max_abs_diff,
    "results_file": args.results,
})
print(f"(torchvision {torchvision.__version__})")
