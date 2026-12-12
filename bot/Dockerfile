# The live bot on OKX: its own slim image, built with bot/ as the context (live-bot-okx.md §3.6, §3.10).
# The project's Dockerfile and its `web`-last rule are not involved.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml ./
COPY okxbot ./okxbot
RUN pip install . && useradd --uid 10001 --no-create-home okxbot

# No secret is baked in: every variable comes from Render's environment at run time.
USER okxbot
CMD ["python", "-m", "okxbot"]
