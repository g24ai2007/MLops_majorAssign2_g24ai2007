# Dockerfile
FROM python:3.11-slim

# Install system deps (for Pillow)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libjpeg-dev \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy app code
COPY . /app

# Expose port
EXPOSE 5000

# Ensure the saved model is present. The CI/build process should have copied savedmodel.pth into the image,
# or you can mount it. This image expects savedmodel.pth in the workdir.
ENV FLASK_APP=app.py
ENV PYTHONUNBUFFERED=1

# Use gunicorn for running Flask in production
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app", "--workers", "2"]
