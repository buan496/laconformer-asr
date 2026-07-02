FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ASR_MAX_UPLOAD_MB=80 \
    PORT=5000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

COPY deploy/docker/requirements.txt /tmp/requirements.txt

RUN python -m pip install --no-cache-dir --upgrade pip wheel setuptools \
    && python -m pip install --no-cache-dir torch==2.6.0+cpu torchaudio==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r /tmp/requirements.txt

COPY app.py /app/app.py
COPY src /app/src
COPY templates /app/templates
COPY static /app/static
COPY checkpoints/asr /app/checkpoints/asr
COPY demo_audio /app/demo_audio

RUN mkdir -p /app/data /app/logs

EXPOSE 5000

CMD ["gunicorn", "app:app", "--workers", "1", "--bind", "0.0.0.0:5000", "--timeout", "300", "--access-logfile", "-", "--error-logfile", "-"]
