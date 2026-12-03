# Hardened non-root Python 3.12 build for Bank Marketing ML Analytics v1.0.0
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 appgroup \
    && useradd --uid 1000 --gid appgroup --home /app --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static
COPY main.py bank.csv index.html presentation.html dashboard.png model_dashboard.png ./

RUN mkdir -p /app/data && chown -R appuser:appgroup /app

USER 1000:1000

ENV HOST=0.0.0.0
ENV PORT=8080
ENV DATA_CSV_PATH=/app/bank.csv
ENV DB_PATH=/app/data/bank_predictions.db

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8080/healthz || exit 1

CMD ["python", "main.py", "serve"]
