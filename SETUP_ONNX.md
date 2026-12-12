python3 -m venv ~/bsp-onnx/.venv
source ~/bsp-onnx/.venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install onnx onnxscript "onnxruntime==1.26.0"