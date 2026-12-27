# AnomalyDINO image: Python 3.10, PyTorch 2.1.0, CUDA 11.8
#
# Do not rebuild an image that was used for published results: indirect
# dependencies are not pinned and may change.
#
# Build:  docker compose -f models/anomalydino/docker-compose.yml build

FROM --platform=linux/amd64 pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# System libraries for image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# A fixed pip version resolves dependencies identically on every machine
RUN pip install --no-cache-dir "pip==24.3.1"

# Dependencies are a separate layer, so code changes do not reinstall them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# docker-compose.yml mounts the current source code over this copy
COPY src/ src/

CMD ["bash"]
