FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENV HF_HOME=/app/data/lab/hub
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
RUN pip install --no-cache-dir "transformers>=4.57,<5"
COPY config.py .
COPY src/ src/
COPY frontend/ frontend/
# A private checkout may have been created with umask 077.
RUN chmod a+r config.py && chmod -R a+rX src frontend
USER 65534:65534
RUN python -c "from pathlib import Path; from src.api.phase1 import app; app.openapi(); Path('frontend/index.html').read_bytes()"
EXPOSE 8766
CMD ["python", "-m", "uvicorn", "src.api.phase1:app", "--host", "0.0.0.0", "--port", "8766"]
