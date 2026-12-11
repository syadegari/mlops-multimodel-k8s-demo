FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d
ENV PYTHONUNBUFFERED=1
WORKDIR /app
RUN pip install --no-cache-dir "fastapi==0.123.8" "uvicorn[standard]==0.38.0" \
    "scikit-learn==1.7.2" "numpy==2.3.5" "joblib==1.5.2" "scipy==1.16.3" "pydantic==2.12.5"
COPY app.py .
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
