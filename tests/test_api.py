from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_whitespace_input():
    response = client.post("/predict", json={"text": "   "})

    assert response.status_code == 422

def test_valid_input():
    sentence = "The sun above and the moon below."
    response = client.post("/predict", json={"text": sentence})

    assert response.status_code == 200

    response_data = response.json()

    labels = ["Positive", "Negative"]

    assert "Sentiment" in response_data
    assert response_data["Sentiment"] in labels

    assert "Confidence" in response_data
    assert response_data["Confidence"] >= 0
    assert response_data["Confidence"] <= 1

    assert "Sentence" in response_data
    assert response_data["Sentence"] == sentence

def test_negative_sentiment():
    sentence = "I hate puppies."
    response = client.post("/predict", json={"text": sentence})

    response_data = response.json()

    assert response_data["Sentiment"] == "Negative"

def test_positive_sentiment():
    sentence = "I love puppies."
    response = client.post("/predict", json={"text": sentence})

    response_data = response.json()

    assert response_data["Sentiment"] == "Positive"