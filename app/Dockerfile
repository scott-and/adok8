# Layers will be ordered from least frequently changed to most frequently changed to re-use as much cached information as possible
# --------------------------------------------------------------------------------------------------------------------------------

FROM python:3.12-slim

WORKDIR /app

# 1st is source (app/) 2nd is destination (/app within the container)
COPY app/requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY scripts/ ./scripts/

# host 0.0.0.0 to listen all all interfaces, not only localhost
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]