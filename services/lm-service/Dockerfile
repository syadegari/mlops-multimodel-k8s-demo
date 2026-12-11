FROM python:3.10.19-slim-bookworm@sha256:23f63358922e79a794f71be8f3723c84e5ccca9638af3f74456dc73d6184499e
ENV PYTHONUNBUFFERED=1
WORKDIR /app
RUN pip download --no-cache-dir --no-deps -d /tmp --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu" \
    && pip install --no-cache-dir /tmp/torch-*.whl "fastapi==0.123.5" "uvicorn[standard]==0.38.0" \
       "transformers==4.57.3" "numpy==2.1.2" "pydantic==2.12.5" \
    && rm /tmp/torch-*.whl
COPY app.py .
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
