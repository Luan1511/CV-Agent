FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt
COPY config.py .
COPY src/ src/
COPY frontend/ frontend/
EXPOSE 8766
CMD ["python", "-m", "uvicorn", "src.api.phase1:app", "--host", "0.0.0.0", "--port", "8766"]
