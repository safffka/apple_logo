FROM python:3.11-slim

# --------------------
# System deps
# --------------------
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# --------------------
# Workdir
# --------------------
WORKDIR /app

# --------------------
# Python deps
# --------------------
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --------------------
# Project files
# --------------------
COPY api ./api
COPY models ./models

# --------------------
# Expose port
# --------------------
EXPOSE 8000

# --------------------
# Run API
# --------------------
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
