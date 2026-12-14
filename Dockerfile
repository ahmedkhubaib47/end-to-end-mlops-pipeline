FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/

# Train a model artifact at image build time so the service starts
# with a versioned model. In a real deployment the artifact would be
# promoted from a model registry instead of trained in the image.
RUN PYTHONPATH=src python scripts/train.py

ENV MODEL_ARTIFACT_DIR=/app/artifacts/models
EXPOSE 8000

CMD ["uvicorn", "mlops.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
