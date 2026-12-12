# Running the benchmarks

All three frameworks are measured in the same way: the inference scripts share
`bench_utils.py`, take the same command-line options and append one line per run
to `results/results.csv`.

## Scripts

| Framework    | Build (once per device + batch size) | Inference (measured)       |
|--------------|---------------------------------------|----------------------------|
| PyTorch 2    | –                                     | `PyTorch2_Inference.py`    |
| ONNX Runtime | `ONNXRuntime_Build.py`                | `ONNXRuntime_Inference.py` |
| Apache TVM   | `ApacheTVM_Build.py` (tunes + compiles) | `ApacheTVM_Inference.py` |

Common options:

```
--device cpu|cuda   --batch-size N   --threads N   --rep N
--warmup-runs 10    --measurement-runs 50   --energy-runs 50
--results results/results.csv
--trials-per-task 16            (TVM build only: tuning budget)
```

Example on a laptop:

```bash
python ApacheTVM_Build.py --device cpu --batch-size 8
python ApacheTVM_Inference.py --device cpu --batch-size 8 --rep 1
```

Generated files go to `artifacts/` (models, inputs, reference outputs) and
`tuning_logs/<device>_bs<N>/` (TVM tuning results, reused automatically).

## Python environments (HPC)

The V100 is not supported by CUDA 13, so everything uses CUDA 12 builds.
`nvidia-ml-py` is needed for GPU memory and energy.

Only the PyTorch environment needs the CUDA build of PyTorch. The ONNX Runtime and
TVM environments only use PyTorch to export the model on the CPU, so they get the
CPU-only build; this keeps PyTorch's CUDA libraries from clashing with the ones
ONNX Runtime installs.

```bash
# PyTorch 2
python3 -m venv ~/bsp-pytorch/.venv && source ~/bsp-pytorch/.venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install numpy nvidia-ml-py

# ONNX Runtime (onnxruntime-gpu also runs on CPU; [cuda,cudnn] installs the CUDA 12 libraries)
python3 -m venv ~/bsp-onnx/.venv && source ~/bsp-onnx/.venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
pip install onnx onnxscript "onnxruntime-gpu[cuda,cudnn]==1.26.0" nvidia-ml-py

# Apache TVM
python3 -m venv ~/bsp-tvm/.venv && source ~/bsp-tvm/.venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
pip install "apache-tvm==0.27.0.post1" "apache-tvm-ffi==0.1.14.post1" psutil cloudpickle xgboost nvidia-ml-py
```

TVM also needs `g++` (for compiling tuning candidates) and, on GPU, `nvcc` from
`module load system/CUDA/12.6.0` (the GPU job script loads it).

## Slurm jobs

One job per framework and device, each running 3 batch sizes x 10 repetitions:

```bash
mkdir -p results
sbatch jobs/cpu.sh pytorch2
sbatch jobs/cpu.sh onnxruntime
sbatch jobs/cpu.sh tvm
sbatch jobs/gpu.sh pytorch2
sbatch jobs/gpu.sh onnxruntime
sbatch jobs/gpu.sh tvm
squeue -u $USER
```

Before submitting, check in the job scripts: the environment paths, the partition
(all CPU runs on the same node type), and whether to enable `--exclusive` for clean
CPU energy numbers.

## Results

```bash
python summarize_results.py                    # mean +- standard deviation per setup
python summarize_results.py --latex latency_ms  # rows for a LaTeX table
```

`results/build_times.csv` contains build and TVM tuning times.
