FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENV HF_HOME=/app/data/lab/hub
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt
ARG TORCH_TARGET=cpu
RUN pip install --no-cache-dir --index-url "https://download.pytorch.org/whl/${TORCH_TARGET}" torch==2.7.1 torchvision==0.22.1
RUN pip install --no-cache-dir "transformers>=4.57,<5" "scipy>=1.11,<2" "pycocotools>=2.0.7,<3" "sentencepiece>=0.2,<1" "protobuf>=7,<8"
COPY config.py .
COPY src/ src/
COPY frontend/ frontend/
# A private checkout may have been created with umask 077.
RUN chmod a+r config.py && chmod -R a+rX src frontend
USER 65534:65534
RUN python -c "from pathlib import Path; from src.api.phase1 import app; app.openapi(); Path('frontend/index.html').read_bytes()"
RUN python -c "from PIL import Image; from transformers import Owlv2ImageProcessor; Owlv2ImageProcessor(size=dict(height=32, width=32))(Image.new('RGB', (16, 24)), return_tensors='pt')"
EXPOSE 8766
CMD ["python", "-m", "uvicorn", "src.api.phase1:app", "--host", "0.0.0.0", "--port", "8766"]
