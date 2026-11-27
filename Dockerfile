FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libssl-dev \
    libffi-dev \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY yarGen.py .
COPY crea_dataset.py .
COPY feature_engineering.py .
COPY tokenizer.py .
COPY train_model_tf.py .
COPY tf_scorer.py .

# Create necessary directories
RUN mkdir -p model token dataset output

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV TF_CPP_MIN_LOG_LEVEL=2

# Default command
ENTRYPOINT ["python3", "yarGen.py"]
CMD ["--help"]

# Metadata
LABEL maintainer="your-email@example.com"
LABEL description="yarML - YARA Rule Generator with TensorFlow ML"
LABEL version="0.26.0-ML"
