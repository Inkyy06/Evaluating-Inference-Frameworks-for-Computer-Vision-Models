"""Shared helpers for all benchmark scripts (PyTorch 2, ONNX Runtime, Apache TVM).

Every inference script uses the same command-line options, the same memory and
energy measurements, and appends one line per run to the same CSV file, so the
frameworks are measured in exactly the same way.
"""

import argparse
import csv
import datetime
import os
import platform
import socket
from pathlib import Path

# Folder for generated files (exported/compiled models, inputs, reference outputs)
ARTIFACTS = Path("artifacts")

# Columns of the results CSV (same for every framework)
RESULT_COLUMNS = [
    "framework", "framework_version", "device", "batch_size", "threads", "rep",
    "latency_ms", "throughput_ips",
    "baseline_rss_mib", "peak_rss_mib", "added_rss_mib", "gpu_mem_mib",
    "energy_j_per_image", "energy_scope",
    "model_load_ms", "first_result_ms", "max_abs_diff",
    "host", "slurm_job_id", "timestamp",
]


def parse_args(description):
    # Command-line options shared by all scripts, e.g.
    #   python ApacheTVM_Inference.py --device cpu --batch-size 8 --rep 3
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8,
                        help="number of CPU threads (same for all frameworks)")
    parser.add_argument("--rep", type=int, default=0,
                        help="repetition number, only written to the CSV")
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--measurement-runs", type=int, default=50)
    parser.add_argument("--energy-runs", type=int, default=50)
    parser.add_argument("--results", default="results/results.csv",
                        help="CSV file the results are appended to")
    parser.add_argument("--rapl-zone", default="auto",
                        help="RAPL package counter(s) for CPU energy; 'auto' uses the "
                             "CPU package(s) this job runs on")
    parser.add_argument("--gpu-uuid", default=None,
                        help="GPU UUID for NVML (found automatically if not given)")
    parser.add_argument("--trials-per-task", type=int, default=16,
                        help="TVM only: tuning budget per task")
    args = parser.parse_args()

    if min(args.batch_size, args.threads, args.warmup_runs,
           args.measurement_runs, args.energy_runs) < 1:
        parser.error("batch size, threads and run counts must be at least 1")
    return args


def input_file(batch_size):
    # Input tensor shared by all frameworks (same seed -> same values)
    return ARTIFACTS / f"input_bs{batch_size}.npy"


def reference_file(batch_size):
    # Output of the plain PyTorch model for that input, used for the correctness check
    return ARTIFACTS / f"reference_bs{batch_size}.npy"


def read_peak_rss_mib():
    # Peak memory (RAM) of this process so far, in MiB (Linux only)
    if platform.system() != "Linux":
        return None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


# ---------------------------------------------------------------- GPU (NVML)

def nvml_handle(gpu_uuid=None):
    """Return an NVML handle for the GPU this job uses, or (None, reason).

    Slurm sets CUDA_VISIBLE_DEVICES to the GPU(s) given to the job. NVML does not
    look at that variable, so we use it to pick the right physical GPU.
    """
    try:
        import pynvml
    except ImportError:
        return None, "install nvidia-ml-py for GPU memory and energy"
    try:
        pynvml.nvmlInit()
        if gpu_uuid:
            return pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid), None
        if pynvml.nvmlDeviceGetCount() == 1:
            return pynvml.nvmlDeviceGetHandleByIndex(0), None
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        if visible.startswith("GPU-"):
            return pynvml.nvmlDeviceGetHandleByUUID(visible), None
        if visible.isdigit():
            return pynvml.nvmlDeviceGetHandleByIndex(int(visible)), None
        return None, "several GPUs visible; pass --gpu-uuid"
    except pynvml.NVMLError as exc:
        return None, f"NVML error: {exc}"


def gpu_memory_mib(handle):
    # GPU memory used by this process right now, in MiB (as reported by the driver)
    if handle is None:
        return None
    import pynvml
    try:
        for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if proc.pid == os.getpid() and proc.usedGpuMemory is not None:
                return proc.usedGpuMemory / (1024 ** 2)
    except pynvml.NVMLError:
        pass
    return None


# ------------------------------------------------------------------- Energy

def rapl_zones(setting):
    """RAPL package counters to read.

    'auto': the package(s) of the CPU cores this process may run on (Slurm only
    gives a job some of the node's cores). Each package has its own counter
    (intel-rapl:0 = package-0, intel-rapl:1 = package-1, ...).
    """
    if setting != "auto":
        return [Path(setting)]
    base = Path("/sys/class/powercap")
    try:
        packages = {
            int(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id").read_text())
            for cpu in os.sched_getaffinity(0)
        }
        zones = []
        for zone in sorted(base.glob("intel-rapl:*")):
            if zone.name.count(":") != 1:
                continue  # skip sub-zones like intel-rapl:0:0
            name = (zone / "name").read_text().strip()
            if name.startswith("package-") and int(name.split("-")[1]) in packages:
                zones.append(zone)
        return zones
    except (OSError, ValueError, AttributeError):
        return []


def measure_energy(device, run, runs, images_per_run, rapl_zone, sync, gpu_handle):
    """Energy of `runs` calls of run(), as (J per image, scope) or (None, reason).

    CPU: RAPL package counter (Linux). GPU: NVIDIA driver energy counter (NVML).
    `sync` waits until the hardware has finished all pending work.
    """
    if device == "cpu":
        zones = rapl_zones(rapl_zone)
        if not zones:
            return None, "RAPL not available"
        try:
            names = [(z / "name").read_text().strip() for z in zones]
            ranges = [int((z / "max_energy_range_uj").read_text()) for z in zones]
            starts = [int((z / "energy_uj").read_text()) for z in zones]
        except (OSError, ValueError) as exc:
            return None, f"RAPL not available: {exc}"

        for _ in range(runs):
            run()
        sync()

        try:
            ends = [int((z / "energy_uj").read_text()) for z in zones]
        except (OSError, ValueError) as exc:
            return None, f"RAPL end reading failed: {exc}"

        # Sum over the packages, correcting each counter for wraparound
        total_j = sum((e - s) % r for s, e, r in zip(starts, ends, ranges)) / 1_000_000
        scope = "CPU " + "+".join(names)

    else:
        if gpu_handle is None:
            return None, "no NVML handle"
        import pynvml
        try:
            sync()
            start_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu_handle)
            for _ in range(runs):
                run()
            sync()
            end_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu_handle)
        except pynvml.NVMLError as exc:
            return None, f"NVML energy reading failed: {exc}"
        if end_mj < start_mj:
            return None, "GPU energy counter decreased"
        total_j = (end_mj - start_mj) / 1_000
        scope = "GPU"

    return total_j / (runs * images_per_run), scope


# ------------------------------------------------------------------ Results

def report(row):
    """Print the results and append them as one line to the results CSV."""
    def fmt(value, unit="", digits=2):
        if value is None:
            return "N/A"
        return f"{value:.{digits}f}{unit}"

    print(f"\n{row['framework']} {row['framework_version']} | device: {row['device']} "
          f"| batch size: {row['batch_size']} | threads: {row['threads']} | rep: {row['rep']}")
    print(f"1. Latency: {fmt(row['latency_ms'], ' ms/batch')} | "
          f"Throughput: {fmt(row['throughput_ips'], ' images/s')}")
    print(f"2. Memory: peak {fmt(row['peak_rss_mib'], ' MiB')} | "
          f"after import {fmt(row['baseline_rss_mib'], ' MiB')} | "
          f"added {fmt(row['added_rss_mib'], ' MiB')} | GPU {fmt(row['gpu_mem_mib'], ' MiB')}")
    print(f"3. Energy: {fmt(row['energy_j_per_image'], ' J/image', 4)} ({row['energy_scope']})")
    print(f"4. Loading: model load {fmt(row['model_load_ms'], ' ms')} | "
          f"load-to-first-result {fmt(row['first_result_ms'], ' ms')}")
    if row["max_abs_diff"] is not None:
        print(f"Correctness: max difference vs PyTorch {row['max_abs_diff']:.3e}")

    row = dict(row)
    row["host"] = socket.gethostname()
    row["slurm_job_id"] = os.environ.get("SLURM_JOB_ID", "")
    row["timestamp"] = datetime.datetime.now().isoformat(timespec="seconds")

    path = Path(row.pop("results_file"))
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    print(f"Appended results to {path}")
