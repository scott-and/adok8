# adok8

A containerized transformer inference service for sentiment classification, built with PyTorch, FastAPI, and Docker. The project explores how different inference runtimes and quantization strategies affect latency, throughput, memory consumption, and model accuracy.

## Current State

- **Inference:** DistilBERT (`distilbert-base-uncased-finetuned-sst-2-english`) with explicit tokenization, dynamic padding, truncation, forward pass using `torch.inference_mode()`, and softmax post-processing.
- **API:** FastAPI with Pydantic request validation, rejecting empty and whitespace-only inputs before inference.
- **Containerization:** Python 3.12 slim, CPU-only PyTorch, and Docker layer caching.
- **Testing:** Automated API tests using pytest and FastAPI's TestClient, covering input validation, response structure, confidence bounds, and sentiment predictions.

## Container Optimization

The original Docker image included CUDA dependencies despite running inference exclusively on the CPU. Installing CPU-only PyTorch and disabling pip caching reduced the image's reported disk usage by 88.3%.

| Metric | Original | Optimized | Reduction |
|---|---:|---:|---:|
| Disk usage | 15.4 GB | 1.8 GB | 88.3% |
| Content size | 6.22 GB | 387 MB | 93.8% |

Measurements were collected using `docker images`. Both containers returned identical sentiment labels and confidence scores for the same sample input.

## Quick Start

From the repository root:

```bash
docker build -t adok8:cpu -f app/Dockerfile .
docker run --name adok8-cpu -p 8000:8000 adok8:cpu
```

Model weights are downloaded from Hugging Face on first startup.

Interactive API documentation is available at [localhost:8000/docs](http://localhost:8000/docs).

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check service availability |
| POST | `/predict` | Classify sentiment for a single text input |

### Example Request

`POST /predict`

```json
{
  "text": "I loved that movie."
}
```

### Example Response

```json
{
  "Sentiment": "Positive",
  "Confidence": 0.9998749494552612,
  "Sentence": "I loved that movie."
}
```

Missing, empty, and whitespace-only inputs return HTTP `422`.

## Testing

With the application dependencies installed:

```bash
python -m pip install pytest httpx
python -m pytest
```

## Planned Benchmarks

Compare three inference configurations using the same pretrained checkpoint and evaluation dataset:

- PyTorch FP32
- ONNX Runtime FP32
- ONNX Runtime INT8 (dynamic quantization)

### Evaluation Metrics

- Classification accuracy on the SST-2 validation split
- Prediction agreement across runtimes
- Inference and end-to-end API latency (p50, p95, p99)
- Throughput across batch sizes
- Peak memory consumption
- Model size on disk

Benchmark results will include hardware specifications, runtime configurations, and reproduction instructions.
