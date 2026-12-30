import onnxruntime as ort
import numpy as np
from transformers import AutoTokenizer
from pathlib import Path


MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"
# verify the path below; manually updated to assess quantization
ONNX_PATH = str(Path(__file__).with_name("distilbert_int8.onnx"))

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

session = ort.InferenceSession(
    ONNX_PATH,
    providers=["CPUExecutionProvider"]
)

def predict(text):
    inputs = tokenizer(
        text,
        padding=True,
        truncation=True,
        return_tensors="np",
        return_token_type_ids=False,
    )

    outputs = session.run(["logits"], dict(inputs))
    logits = outputs[0]

    # manual softmax

    # shift logits by taking max
    shifted_logits = logits - np.max(logits, axis=-1, keepdims=True)

    # raises Euler's number to the power of each shifted logit
    # allows for positive values but preserves ranking / emphasis differences between logits
    exponentials = np.exp(shifted_logits)

    # normalize; every value is divided by its own row's total, resulting in proportional value between 0 and 1
    probabilities = exponentials / np.sum(exponentials, axis=-1, keepdims=True)

    prediction_ids = np.argmax(probabilities, axis=-1)
    confidences = np.max(probabilities, axis=-1)

    prediction_labels = []

    for prediction in prediction_ids:
        if prediction == 1:
            prediction_labels.append("Positive")
        else:
            prediction_labels.append("Negative")

    if isinstance(text, str):
        return prediction_labels[0], confidences[0].item(), text

    if isinstance(text, list):
        return prediction_labels, confidences.tolist(), text

# added for quantization testing; will not affect other scripts
if __name__ == "__main__":
    print(predict([
        "I love this movie.",
        "I absolutely hated this movie.",
        "The acting was phenomenal."
    ]))