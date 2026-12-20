FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY support support
COPY scripts scripts
COPY app.py .
RUN groupadd --system support && useradd --system --gid support --create-home support \
    && mkdir -p /app/data && chown support:support /app/data
USER support
ENV SUPPORT_API=http://api:8000
EXPOSE 8000 8501
CMD ["sh", "-c", "python -m scripts.seed && exec uvicorn support.api:app --host 0.0.0.0 --port 8000 --workers 1"]

