FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp1 is required by LightGBM; tesseract supports the receipt parser.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# 8001 = unified LightGBM FastAPI service, 8501 = Streamlit dashboard
EXPOSE 8001 8501

# Default command runs the ML API. docker-compose overrides this for Streamlit.
CMD ["uvicorn", "api.ml_api:app", "--host", "0.0.0.0", "--port", "8001"]
