import time

import numpy as np
import onnxruntime as ort

import bench_utils as bu

# Memory used by Python and ONNX Runtime itself, before loading the model
baseline_mib = bu.read_peak_rss_mib()

args = bu.parse_args("ONNX Runtime inference benchmark (loads the file saved by ONNXRuntime_Build.py)")
model_file = bu.ARTIFACTS / f"resnet50_bs{args.batch_size}.onnx"

# Execution provider = the hardware backend ONNX Runtime runs on
provider = "CUDAExecutionProvider" if args.device == "cuda" else "CPUExecutionProvider"

gpu_handle = None
if args.device == "cuda":
    # Load the CUDA and cuDNN libraries installed with onnxruntime-gpu[cuda,cudnn]
    ort.preload_dlls()
    gpu_handle, gpu_error = bu.nvml_handle(args.gpu_uuid)
    if gpu_handle is None:
        print(f"WARNING: GPU memory/energy not measured ({gpu_error})")

# Session settings: fixed thread count and all graph optimisations
options = ort.SessionOptions()
options.intra_op_num_threads = args.threads
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

# Input and PyTorch reference output saved by the build script
x = np.load(bu.input_file(args.batch_size))
reference_output = np.load(bu.reference_file(args.batch_size))

load_start = time.perf_counter()

# Load the model (ONNX Runtime optimises the graph while creating the session)
session = ort.InferenceSession(str(model_file), options, providers=[provider])
model_load_ms = (time.perf_counter() - load_start) * 1000

# Make sure ONNX Runtime really uses the requested hardware
used_provider = session.get_providers()[0]
if used_provider != provider:
    raise RuntimeError(f"Requested {provider}, but ONNX Runtime uses {used_provider}")

# Keep input and output on the device between runs (like the other frameworks)
binding = session.io_binding()
binding.bind_ortvalue_input(session.get_inputs()[0].name,
                            ort.OrtValue.ortvalue_from_numpy(x, args.device, 0))
binding.bind_output(session.get_outputs()[0].name, args.device)


def run_model():
    # Runs the model once and waits until the hardware has finished
    session.run_with_iobinding(binding)
    binding.synchronize_outputs()


# First run, also the first warm-up run
run_model()
first_result_ms = (time.perf_counter() - load_start) * 1000

# Remaining warm-up runs
for _ in range(args.warmup_runs - 1):
    run_model()

# Timed runs
start_time = time.perf_counter()
for _ in range(args.measurement_runs):
    run_model()
total_time_seconds = time.perf_counter() - start_time

# Memory before the energy test
peak_mib = bu.read_peak_rss_mib()
gpu_mem_mib = bu.gpu_memory_mib(gpu_handle)

# Energy test, separate from the speed test
energy_per_image, energy_scope = bu.measure_energy(
    device=args.device,
    run=run_model,
    runs=args.energy_runs,
    images_per_run=args.batch_size,
    rapl_zone=args.rapl_zone,
    sync=binding.synchronize_outputs,
    gpu_handle=gpu_handle,
)

# Correctness check against the plain PyTorch output
output = binding.copy_outputs_to_cpu()[0]
max_abs_diff = float(np.abs(reference_output - output).max())

bu.report({
    "framework": "onnxruntime",
    "framework_version": ort.__version__,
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
