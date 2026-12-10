from fastapi import FastAPI
from pydantic import BaseModel, Field
from scripts.pytorch_baseline import predict as predict_sentiment

app = FastAPI()

class PredictionRequest(BaseModel):
    text: str = Field(pattern=r"\S")

@app.post("/predict")
def predict(request: PredictionRequest):
    label, confidence, text = predict_sentiment(request.text)

    return {"Sentiment": label, "Confidence": confidence, "Sentence": text}


@app.get("/health")
def health_check():
    return {"status": "ok"}