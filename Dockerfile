# Smart College Event Ecosystem
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SCEE_HOST=0.0.0.0 \
    SCEE_PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scee ./scee
COPY tools ./tools

RUN useradd --create-home --uid 10001 scee && chown -R scee:scee /app
USER scee

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://127.0.0.1:8000/health').status_code==200 else 1)"

CMD ["uvicorn", "scee.main:app", "--host", "0.0.0.0", "--port", "8000"]
