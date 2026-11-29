# Apache TVM – Setup

## Environment
- OS: <Ubuntu 26.04.1 LTS> (WSL on Windows 11)
- CPU: <AMD Ryzen 7 9800X3D 8-Core Processor>
- Python: <3.14.4>
- apache-tvm: 0.27.0.post1
- torch: <2.15.0+cpu>
- torchvision: <0.29.2+cpu>

## Installation
```bash
python3 -m venv ~/bsp-tvm/.venv
source ~/bsp-tvm/.venv/bin/activate
pip install "apache-tvm==0.27.0.post1"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "apache-tvm-ffi==0.1.14.post1" psutil cloudpickle xgboost
sudo apt install -y build-essential
install "apache-tvm-ffi==0.1.14.post1" psutil cloudpickle xgboost
```

## Model
- Model: ResNet50
- Weights: ResNet50_Weights.IMAGENET1K_V2
- Input shape: [1, 3, 224, 224]
- Precision: FP32
- Input: random tensor, seed 31 (same as PyTorch script)

## Pipeline (ApacheTVM_Inference.py)
1. Load ResNet50 with PyTorch/torchvision
2. Export with `torch.export.export`
3. Convert to TVM with `from_exported_program`
4. Compile with `tvm.compile(..., target="llvm")` (CPU)
5. Run with `relax.VirtualMachine` on `tvm.cpu()`

## Verification
Output compared with plain PyTorch on the same input:
max absolute difference = 2.86e-06 → outputs match.

## Run
```bash
python ApacheTVM_Inference.py
```

git config --global user.email "yannickprim2004@gmail.com"
git config --global user.name "Shizuhaa"