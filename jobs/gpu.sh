#!/bin/bash -l
# GPU (V100) benchmarks for one framework on an Iris GPU node:
# 3 batch sizes x REPS repetitions.
#
# Usage (from the repository folder):
#   mkdir -p results
#   sbatch jobs/gpu.sh pytorch2       (or: onnxruntime, tvm)
#SBATCH --job-name=bench-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --output=results/slurm-%x-%j.out

set -euo pipefail

FRAMEWORK=${1:?usage: sbatch jobs/gpu.sh <pytorch2|onnxruntime|tvm>}
BATCH_SIZES="1 8 32"
REPS=10
THREADS=7

# CUDA 12.6 (the V100 is not supported by CUDA 13). TVM compiles its GPU code
# with nvcc from this module.
module load system/CUDA/12.6.0
export TVM_CUDA_COMPILE_MODE=nvcc

# Python environment of each framework (adapt to your own paths)
case "$FRAMEWORK" in
    pytorch2)    VENV=~/bsp-pytorch/.venv; SCRIPT=PyTorch2_Inference.py;  BUILD="" ;;
    onnxruntime) VENV=~/bsp-onnx/.venv;    SCRIPT=ONNXRuntime_Inference.py; BUILD=ONNXRuntime_Build.py ;;
    tvm)         VENV=~/bsp-tvm/.venv;     SCRIPT=ApacheTVM_Inference.py;  BUILD=ApacheTVM_Build.py ;;
    *) echo "unknown framework: $FRAMEWORK"; exit 1 ;;
esac
source "$VENV/bin/activate"

echo "Job $SLURM_JOB_ID on $(hostname): $FRAMEWORK on GPU"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

for BS in $BATCH_SIZES; do
    # Build once per batch size (export / tuning + compilation)
    if [ -n "$BUILD" ]; then
        python "$BUILD" --device cuda --batch-size "$BS" --threads "$THREADS"
    fi
    for REP in $(seq 1 "$REPS"); do
        python "$SCRIPT" --device cuda --batch-size "$BS" --threads "$THREADS" --rep "$REP"
    done
done
