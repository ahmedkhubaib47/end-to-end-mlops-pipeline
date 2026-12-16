# Configuration only: this image definition has not been built or
# deployed as part of this demonstration (no Docker daemon was
# available in the development environment). Building it requires
# network access at build time to download the public UCI dataset and
# train the champion artifact; in a real deployment the promoted
# artifact would be pulled from a model registry instead.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/

RUN python scripts/download_data.py && python scripts/train.py

ENV MODEL_ARTIFACT_DIR=/app/artifacts/models
ENV MODEL_CHAMPION_PATH=/app/artifacts/champion.json
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "mlops.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
