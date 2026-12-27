# Image for the unmodified official SimpleNet code (reference check only).
#
# Based on the image of the benchmark, so PyTorch, CUDA and torchvision are the same.
# metrics.py of the official code needs numpy < 1.24 and pandas < 2.
#
# Build:  docker build -t simplenet-official -f third_party/simplenet_official.Dockerfile third_party

FROM simplenet-simplenet

RUN pip install --no-cache-dir \
    numpy==1.23.5 \
    pandas==1.5.3 \
    click==8.1.7 \
    timm==0.9.12 \
    tensorboard==2.15.1 \
    opencv-python-headless==4.8.1.78 \
    scikit-image==0.22.0 \
    tqdm==4.66.1
