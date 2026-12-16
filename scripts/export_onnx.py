from scripts.pytorch_baseline import tokenizer, model
from scripts.benchmark import generate_input
import torch

token_count = 16

input_tensor = tokenizer(
        [generate_input(token_count)] * 2, # * 2 so that pytorch exporter doesn't read a 1 as a fixed constant
        padding=True,
        truncation=True,
        return_tensors="pt",)

input_ids = input_tensor["input_ids"]
attention_mask = input_tensor["attention_mask"]

batch_size = torch.export.Dim("batch_size", min=1, max=32)
sequence_length = torch.export.Dim("sequence_length", min=2, max=512)

dynamic_shapes = (
    {0: batch_size, 1: sequence_length}, # input ids
    {0: batch_size, 1: sequence_length}, # attention mask
)

torch.onnx.export(
    model,
    (input_ids, attention_mask),
    "distilbert_fp32.onnx",
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_shapes=dynamic_shapes,
    dynamo=True,
)