import os
import sys

# The thread count must be set before importing tvm, so read it from the
# command line first (bench_utils parses all options properly below)
threads = "8"
if "--threads" in sys.argv:
    threads = sys.argv[sys.argv.index("--threads") + 1]
os.environ["TVM_NUM_THREADS"] = threads

import time

import numpy as np
import tvm
from tvm import relax

import bench_utils as bu

# Memory used by Python and TVM itself, before loading the model
baseline_mib = bu.read_peak_rss_mib()

args = bu.parse_args("Apache TVM inference benchmark (loads the model saved by ApacheTVM_Build.py)")
model_file = bu.ARTIFACTS / f"tvm_{args.device}_bs{args.batch_size}.so"

dev = tvm.cuda() if args.device == "cuda" else tvm.cpu()

gpu_handle = None
if args.device == "cuda":
    gpu_handle, gpu_error = bu.nvml_handle(args.gpu_uuid)
    if gpu_handle is None:
        print(f"WARNING: GPU memory/energy not measured ({gpu_error})")

# Input and PyTorch reference output saved by the build script
x = np.load(bu.input_file(args.batch_size))
reference_output = np.load(bu.reference_file(args.batch_size))

load_start = time.perf_counter()

# Load the compiled model
lib = tvm.runtime.load_module(str(model_file))
vm = relax.VirtualMachine(lib, dev)
model_load_ms = (time.perf_counter() - load_start) * 1000

# Copy the input to the device once
tvm_input = tvm.runtime.tensor(x, dev)

# First run, also the first warm-up run
output = vm["main"](tvm_input)
dev.sync()
first_result_ms = (time.perf_counter() - load_start) * 1000

# Remaining warm-up runs
for _ in range(args.warmup_runs - 1):
    output = vm["main"](tvm_input)
dev.sync()

# Timed runs
start_time = time.perf_counter()
for _ in range(args.measurement_runs):
    output = vm["main"](tvm_input)
dev.sync()
total_time_seconds = time.perf_counter() - start_time

# Memory before the energy test
peak_mib = bu.read_peak_rss_mib()
gpu_mem_mib = bu.gpu_memory_mib(gpu_handle)

# Energy test, separate from the speed test
energy_per_image, energy_scope = bu.measure_energy(
    device=args.device,
    run=lambda: vm["main"](tvm_input),
    runs=args.energy_runs,
    images_per_run=args.batch_size,
    rapl_zone=args.rapl_zone,
    sync=dev.sync,
    gpu_handle=gpu_handle,
)

# Correctness check against the plain PyTorch output
max_abs_diff = float(np.abs(reference_output - output[0].numpy()).max())

bu.report({
    "framework": "tvm",
    "framework_version": tvm.__version__,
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
