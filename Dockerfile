# Production container for Google Cloud Run (or any container host)
FROM python:3.12-slim

# System OCR and PDF utilities (Tesseract + Poppler for scanned PDFs and AES decryption)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

COPY . .

# OpenRouter-first open-source LLM fallback chain (set API keys via Cloud Run secrets/env vars)
ENV LLM_CHAIN="https://openrouter.ai/api/v1|meta-llama/llama-3.3-70b-instruct:free|OPENROUTER_API_KEY,https://openrouter.ai/api/v1|google/gemma-4-31b-it:free|OPENROUTER_API_KEY,https://openrouter.ai/api/v1|qwen/qwen3-32b:free|OPENROUTER_API_KEY,https://api.groq.com/openai/v1|openai/gpt-oss-120b|GROQ_API_KEY,https://api.groq.com/openai/v1|openai/gpt-oss-20b|GROQ_API_KEY"
ENV PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["python", "app/app.py"]
