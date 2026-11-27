# Deployment Guide

Comprehensive guide for deploying yarML in various environments.

## Table of Contents
1. [Local Installation](#local-installation)
2. [Docker Deployment](#docker-deployment)
3. [GPU Optimization](#gpu-optimization)
4. [Cloud Deployment](#cloud-deployment)
5. [Production Setup](#production-setup)
6. [Monitoring & Logging](#monitoring--logging)
7. [Troubleshooting](#troubleshooting)

## Local Installation

### Requirements
- Python 3.8+
- 8GB+ RAM (16GB recommended)
- 10GB+ disk space (for models and datasets)
- pip/conda package manager

### Step-by-Step

#### 1. Clone Repository
```bash
git clone https://github.com/yourusername/yarml.git
cd yarml
```

#### 2. Create Virtual Environment
```bash
# Using venv
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Or using conda
conda create -n yarml python=3.10
conda activate yarml
```

#### 3. Install Dependencies
```bash
# Basic installation
pip install -r requirements.txt

# With development tools
pip install -r requirements.txt -r requirements-dev.txt

# With GPU support
pip install tensorflow[and-cuda]>=2.10.0
pip install -r requirements.txt
```

#### 4. Verify Installation
```bash
python3 -c "import tensorflow as tf; print(tf.__version__)"
python3 yarGen.py --version
```

#### 5. Download Pre-trained Model (Optional)
```bash
mkdir -p model token dataset
# Download from GitHub releases or S3
wget https://github.com/yourusername/yarml/releases/download/v0.26.0/yara_scorer_cnn_v2.h5
mv yara_scorer_cnn_v2.h5 model/
```

### Usage
```bash
# Generate YARA rules with ML
python3 yarGen.py \
  -m /path/to/malware \
  -g /path/to/goodware \
  -o output.yar \
  --ml

# Legacy mode (if ML unavailable)
python3 yarGen.py -m /path/to/malware -o output.yar
```

---

## Docker Deployment

### Quick Start

#### 1. Build Docker Image
```bash
docker build -t yarml:latest .

# Or pull pre-built image
docker pull yourusername/yarml:latest
```

#### 2. Run Container
```bash
docker run -v /malware:/app/malware -v /output:/app/output yarml:latest \
  -m /app/malware -o /app/output/rules.yar --ml
```

#### 3. Using Docker Compose
```bash
docker-compose up -d

# View logs
docker-compose logs -f yarml
```

### Docker Configuration

#### Dockerfile Details
```dockerfile
FROM python:3.10-slim
WORKDIR /app
# ... dependencies ...
ENTRYPOINT ["python3", "yarGen.py"]
```

#### Volume Mounting
```bash
# Input samples (read-only)
-v /malware/path:/app/malware:ro

# Output rules (read-write)
-v /output/path:/app/output:rw

# Models (read-write, for caching)
-v /models/path:/app/model:rw
```

#### Docker Compose Services
- **yarml**: Main generator service
- **jupyter**: Interactive notebook (optional)
- **tensorboard**: Training visualization (optional)

### Commands

```bash
# Build
docker-compose build

# Start services
docker-compose up -d

# Stop services
docker-compose down

# View logs
docker-compose logs -f [service-name]

# Execute command in container
docker-compose exec yarml python3 yarGen.py --help

# Remove volumes (careful!)
docker-compose down -v
```

---

## GPU Optimization

### NVIDIA GPU Setup

#### 1. Install NVIDIA Docker
```bash
# Ubuntu/Debian
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update && sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

#### 2. Enable GPU in Docker
```bash
# In docker-compose.yml
runtime: nvidia
environment:
  - CUDA_VISIBLE_DEVICES=0
```

#### 3. Verify GPU Access
```bash
docker run --rm --runtime=nvidia nvidia/cuda:11.2-base nvidia-smi
```

#### 4. Run with GPU
```bash
docker-compose up -d yarml

# Check TensorFlow GPU usage
docker-compose exec yarml python3 -c \
  "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### AMD GPU Setup (DirectML)

#### 1. Install DirectML
```bash
pip install tensorflow-directml
```

#### 2. In Docker
```dockerfile
FROM mcr.microsoft.com/windows/servercore:ltsc2022
# ... install Python and dependencies ...
RUN pip install tensorflow-directml
```

### Performance Tuning

#### Mixed Precision Training
```python
# In train_model_tf.py
tf.keras.mixed_precision.set_global_policy('mixed_float16')
```

#### Batch Size Optimization
```python
# For 8GB VRAM
BATCH_SIZE = 256

# For 16GB VRAM
BATCH_SIZE = 2048

# For 24GB VRAM
BATCH_SIZE = 4096
```

#### Memory Growth
```python
# Prevent OOM errors
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

---

## Cloud Deployment

### AWS EC2

#### 1. Launch Instance
```bash
# Choose GPU instance (g4dn.xlarge or better)
# Ubuntu 20.04 LTS AMI

# Connect via SSH
ssh -i key.pem ubuntu@instance-ip
```

#### 2. Setup Environment
```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### 3. Install NVIDIA Drivers
```bash
sudo apt-get install -y nvidia-driver-470
nvidia-smi  # Verify
```

#### 4. Run as Service
```bash
# Create systemd service
sudo tee /etc/systemd/system/yarml.service > /dev/null <<EOF
[Unit]
Description=yarML Generator Service
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/yarml
ExecStart=/home/ubuntu/yarml/venv/bin/python3 yarGen.py -m /data/malware -o /data/output.yar --ml
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl start yarml
sudo systemctl status yarml
```

### Google Cloud Platform

#### 1. Create AI Platform Instance
```bash
gcloud compute instances create yarml-instance \
  --image-family=ubuntu-2004-lts \
  --image-project=ubuntu-os-cloud \
  --machine-type=n1-highmem-4 \
  --accelerator=type=nvidia-tesla-k80,count=1 \
  --install-gpu-driver
```

#### 2. Deploy Container
```bash
# Push image to Container Registry
docker tag yarml:latest gcr.io/PROJECT_ID/yarml:latest
docker push gcr.io/PROJECT_ID/yarml:latest

# Deploy to Cloud Run (for serverless)
gcloud run deploy yarml \
  --image gcr.io/PROJECT_ID/yarml:latest \
  --memory 16Gi \
  --timeout 3600
```

### Azure

#### 1. Create VM
```bash
az vm create \
  --resource-group myResourceGroup \
  --name yarml-vm \
  --image UbuntuLTS \
  --size Standard_NC6 \
  --admin-username azureuser
```

#### 2. Deploy
```bash
# Copy files
az vm run-command invoke \
  --resource-group myResourceGroup \
  --name yarml-vm \
  --command-id RunShellScript \
  --scripts "apt-get update && apt-get install -y python3-pip"

# Or use Container Instances
az container create \
  --resource-group myResourceGroup \
  --name yarml \
  --image yourusername/yarml:latest \
  --memory 16
```

---

## Production Setup

### 1. Configuration Management

Create `config.yml`:
```yaml
ml:
  model_path: "/models/yara_scorer_cnn_v2.h5"
  tokenizer_path: "/tokens/tokenizer.json"
  whitelist_path: "/data/goodware_whitelist.txt"
  confidence_threshold: 0.75
  batch_size: 2048

processing:
  max_samples: 10000
  timeout: 3600
  parallel_workers: 4

output:
  format: "yara"
  directory: "/output"
  backup: true
  retention_days: 90
```

### 2. Logging Setup

```python
import logging
import logging.handlers

# File logging with rotation
handler = logging.handlers.RotatingFileHandler(
    'yarml.log',
    maxBytes=10485760,  # 10MB
    backupCount=5
)

formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
handler.setFormatter(formatter)

logger = logging.getLogger('yarml')
logger.addHandler(handler)
```

### 3. Security Hardening

```bash
# Run as non-root user
useradd -m -s /bin/bash yarml
chown -R yarml:yarml /app

# Set file permissions
chmod 755 /app/yarGen.py
chmod 600 /app/config.yml

# Use secrets management
export TF_MODEL_PATH=$(aws secretsmanager get-secret-value --secret-id tf-model-path | jq -r '.SecretString')
```

### 4. Health Checks

```python
# Health check endpoint
@app.route('/health', methods=['GET'])
def health():
    return {
        'status': 'healthy',
        'model_loaded': ml_scorer.ml_enabled,
        'timestamp': datetime.datetime.now().isoformat()
    }
```

### 5. Backup & Recovery

```bash
#!/bin/bash
# Backup script
BACKUP_DIR="/backups/yarml"
mkdir -p $BACKUP_DIR

# Backup models
tar -czf "$BACKUP_DIR/models_$(date +%Y%m%d).tar.gz" model/

# Backup dataset
tar -czf "$BACKUP_DIR/dataset_$(date +%Y%m%d).tar.gz" dataset/

# Upload to S3
aws s3 sync $BACKUP_DIR s3://my-backup-bucket/yarml/
```

---

## Monitoring & Logging

### Prometheus Metrics

```python
from prometheus_client import Counter, Histogram, generate_latest

# Metrics
rules_generated = Counter('yarml_rules_generated', 'YARA rules generated')
strings_scored = Counter('yarml_strings_scored', 'Strings scored')
processing_time = Histogram('yarml_processing_seconds', 'Processing time')

@app.route('/metrics')
def metrics():
    return generate_latest()
```

### Log Aggregation

#### ELK Stack
```yaml
filebeat:
  inputs:
  - type: log
    paths:
      - /app/yarml.log
output.elasticsearch:
  hosts: ["elasticsearch:9200"]

# View in Kibana: http://localhost:5601
```

#### Splunk
```conf
[monitor:///app/yarml.log]
sourcetype = yarml
index = main
```

### Health Monitoring

```bash
# Check service status
systemctl status yarml

# Monitor resources
htop -p $(pgrep -f yarGen.py)

# Check logs
tail -f /var/log/yarml.log
```

---

## Troubleshooting

### Common Issues

#### 1. Out of Memory (OOM)
```bash
# Symptoms
RuntimeError: Unable to allocate X GB for an array

# Solutions
# - Reduce batch size
BATCH_SIZE = 256

# - Reduce model size
CONV_FILTERS = 128

# - Process in smaller chunks
python3 yarGen.py -m samples --chunk-size 100
```

#### 2. GPU Not Detected
```bash
# Check CUDA installation
nvidia-smi

# Check TensorFlow GPU support
python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# If empty, install CUDA/cuDNN
pip install tensorflow[and-cuda]
```

#### 3. Model Loading Fails
```bash
# Verify model file
file model/yara_scorer_cnn_v2.h5

# Check compatibility
python3 -c "from tensorflow.keras.models import load_model; load_model('model/yara_scorer_cnn_v2.h5')"

# Retrain if necessary
python3 train_model_tf.py
```

#### 4. Tokenizer Mismatch
```bash
# Error
ValueError: Tokenizer configuration mismatch

# Solution
python3 tokenizer.py && python3 train_model_tf.py
```

### Debug Mode

```bash
# Enable verbose logging
python3 yarGen.py -m samples -o rules.yar --ml -v

# Debug with Python debugger
python3 -m pdb yarGen.py -m samples -o rules.yar

# Profile performance
python3 -m cProfile -s cumtime yarGen.py -m samples -o rules.yar
```

---

## Performance Benchmarks

### Hardware Configurations

**Desktop (16GB RAM, CPU)**:
- Samples: 100
- Processing Time: ~5-10 minutes
- Throughput: ~500-1K strings/sec

**Laptop (8GB RAM, CPU)**:
- Samples: 10
- Processing Time: ~2-5 minutes
- Throughput: ~300-500 strings/sec

**Server (32GB RAM, GPU)**:
- Samples: 1000
- Processing Time: ~2-5 minutes
- Throughput: ~20K strings/sec

---

**Last Updated**: January 2024  
**Version**: 0.26.0-ML
