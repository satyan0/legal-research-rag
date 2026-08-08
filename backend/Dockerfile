FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install the lock, not requirements.txt — the latter is unbounded floors, so
# the image would drift with every rebuild. Regenerate per requirements.lock.
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

COPY app ./app

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
