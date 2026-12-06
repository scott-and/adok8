# adok8

Containerized transformer inference service for sentiment classification (`distilbert-base-uncased-finetuned-sst-2-english`) built with FastAPI and Docker, currently being reworked to benchmark and optimize PyTorch and ONNX Runtime inference.

## Current State

* **Inference API (`main.py`):** FastAPI service exposing `/health` and `/predict` for single-text sentiment classification.
* **Container (`Dockerfile`):** Python 3.11 slim image serving the API with Uvicorn on port 8000.
* **PyTorch Baseline (`scripts/pytorch_baseline.py`):** Standalone script breaking out tokenization (dynamic padding and truncation), `torch.inference_mode()` forward pass, softmax post-processing, and tensor shape/data type inspection without the `pipeline()` wrapper.

## Quick Start (Current Service)

```bash
docker build -t adok8 .
docker run -p 8000:8000 adok8
