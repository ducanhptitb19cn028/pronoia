FROM python:3.12-slim

LABEL org.opencontainers.image.title="pronoia" \
      org.opencontainers.image.description="AI-driven observability for OpenTelemetry: real-time behaviour prediction and predictability audit" \
      org.opencontainers.image.licenses="MIT"

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[otlp-proto]" \
 && useradd --create-home --uid 10001 pronoia
USER pronoia

EXPOSE 4318
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:4318/healthz')"
ENTRYPOINT ["pronoia"]
CMD ["serve", "--config", "/etc/pronoia/pronoia.yaml", "--port", "4318"]
