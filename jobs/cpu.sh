#!/bin/bash -l
# CPU benchmarks for one framework: 3 batch sizes x REPS repetitions.
#
# Usage (from the repository folder):
#   mkdir -p results
#   sbatch jobs/cpu.sh pytorch2       (or: onnxruntime, tvm)
#
# All three frameworks must run on the same node type (same cluster/partition).
#SBATCH --job-name=bench-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --partition=batch
#SBATCH --qos=normal
#SBATCH --output=results/slurm-%x-%j.out
# Recommended for clean energy numbers: other jobs on the same CPU would
# otherwise be counted too (but the job may wait longer in the queue).
##SBATCH --exclusive

set -euo pipefail

FRAMEWORK=${1:?usage: sbatch jobs/cpu.sh <pytorch2|onnxruntime|tvm>}
BATCH_SIZES="1 8 32"
REPS=10
THREADS=8

# Python environment of each framework (adapt to your own paths)
case "$FRAMEWORK" in
    pytorch2)    VENV=~/bsp-pytorch/.venv; SCRIPT=PyTorch2_Inference.py;  BUILD="" ;;
    onnxruntime) VENV=~/bsp-onnx/.venv;    SCRIPT=ONNXRuntime_Inference.py; BUILD=ONNXRuntime_Build.py ;;
    tvm)         VENV=~/bsp-tvm/.venv;     SCRIPT=ApacheTVM_Inference.py;  BUILD=ApacheTVM_Build.py ;;
    *) echo "unknown framework: $FRAMEWORK"; exit 1 ;;
esac
source "$VENV/bin/activate"

echo "Job $SLURM_JOB_ID on $(hostname): $FRAMEWORK on CPU, threads $THREADS"
lscpu | grep "Model name"

for BS in $BATCH_SIZES; do
    # Build once per batch size (export / tuning + compilation)
    if [ -n "$BUILD" ]; then
        python "$BUILD" --device cpu --batch-size "$BS" --threads "$THREADS"
    fi
    for REP in $(seq 1 "$REPS"); do
        python "$SCRIPT" --device cpu --batch-size "$BS" --threads "$THREADS" --rep "$REP"
    done
done
