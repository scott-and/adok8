from pathlib import Path
from onnxruntime.quantization import quantize_dynamic, QuantType

FP32_PATH = Path(__file__).with_name("distilbert_fp32.onnx")
INT8_PATH = Path(__file__).with_name("distilbert_int8.onnx")

quantize_dynamic(
    model_input=FP32_PATH,
    model_output=INT8_PATH,
    weight_type=QuantType.QInt8
)