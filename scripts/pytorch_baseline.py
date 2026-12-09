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

    # print("input_ids shape:", inputs["input_ids"].shape, "\ndata type:", inputs["input_ids"].dtype)
    # print("attention_mask shape:", inputs["attention_mask"].shape, "\ndata type:", inputs["attention_mask"].dtype)
    # print("attention_mask values:\n", inputs["attention_mask"])

    ########################################################################################################################
    # block 3: run forward pass without gradient tracking (not needed for inference)
    ########################################################################################################################
    # no_grad() works here, but inference_mode disables gradient tracking and tensor ver. tracking; slightly faster
    with torch.inference_mode():
        outputs = model(**inputs)  # passes tokenized input to model;
        # must match unless model is fine-tuned on new data w/ no vocabulary change.
        logits = outputs.logits

    # print("logits shape:", logits.shape, "\ndata type:", logits.dtype)
    # print("raw logits:\n", logits)

    ########################################################################################################################
    # block 4: convert raw logits into softmax probabilities and human-readable labels
    ########################################################################################################################
    probability = torch.softmax(logits, dim=-1)  # dim -1 to take last dimension; would work for 1D or 3D tensors too
    prediction_id = torch.argmax(probability, dim=-1).item()  # return winning class index (0 or 1)

    confidence = probability[0, prediction_id].item()
    prediction_label = ""

    if prediction_id == 1:
        prediction_label = "Positive"
    else:
        prediction_label = "Negative"

    return prediction_label, confidence, text

if __name__ == "__main__":
    print(predict("I saw that movie."))