from time import process_time_ns

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"

########################################################################################################################
# block 1: load tokenizer and model, afterward switch model to evaluation mode
########################################################################################################################
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.eval()

########################################################################################################################
# block 2: write test sentences of considerably different length, then tokenize them (in a function)
########################################################################################################################
def predict(text):
    inputs = tokenizer(
        text,
        padding=True,  # dynamic; was previously fixed
        truncation=True,  # max token length; configured in tokenizer_config.json
        return_tensors="pt",
    )

    ########################################################################################################################
    # block 3: run forward pass without gradient tracking (not needed for inference)
    ########################################################################################################################
    # no_grad() works here, but inference_mode disables gradient tracking and tensor ver. tracking; slightly faster
    with torch.inference_mode():
        outputs = model(**inputs)  # passes tokenized input to model;
        # must match unless model is fine-tuned on new data w/ no vocabulary change.
        logits = outputs.logits
    ########################################################################################################################
    # block 4: convert raw logits into softmax probabilities and human-readable labels
    ########################################################################################################################
    probability = torch.softmax(logits, dim=-1)
    confidences, prediction_ids = torch.max(probability, dim=-1)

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

if __name__ == "__main__":
    print(predict([
        "I love this movie.",
        "I absolutely hated this movie.",
        "The acting was phenomenal."
    ]))

    print("\n")

    print(predict("The moon, so gentle, isn't it?"))