FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
# GEMINI_API_KEY must be provided at runtime, e.g. docker run --env-file .env ...
CMD ["uvicorn", "rag_api:app", "--host", "0.0.0.0", "--port", "8000"]
