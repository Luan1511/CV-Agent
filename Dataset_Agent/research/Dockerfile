# Research image: the GPU test image plus the detector-training and analysis libraries.
#   docker build -f research/Dockerfile -t cv-agent-research:dev .
ARG BASE=cv-agent-dev:test
FROM ${BASE}
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "ultralytics>=8.3,<9" "timm>=1,<2" "statsmodels>=0.14,<1" \
    "matplotlib>=3.8,<4" "git+https://github.com/ultralytics/CLIP.git" \
    && python -c "import ultralytics, timm, statsmodels, matplotlib, clip, cv2; print(ultralytics.__version__)"
ENV YOLO_CONFIG_DIR=/work/ultralytics HF_HOME=/hf TORCH_HOME=/work/torch-cache MPLCONFIGDIR=/tmp
USER 65534:65534
