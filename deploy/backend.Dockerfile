FROM python:3.10-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-lstm-cpu.txt requirements-runtime.txt ./
RUN python -m pip install --upgrade pip

RUN python -m pip install --extra-index-url https://pypi.org/simple -r requirements-lstm-cpu.txt \
    && python -m pip install -r requirements-runtime.txt \
    && python -m pip check

COPY src ./src
COPY configs ./configs
COPY docs ./docs
COPY reports/FD001/official_test ./reports/FD001/official_test
COPY reports/FD001/uncertainty/final_calibration.json ./reports/FD001/uncertainty/final_calibration.json
COPY reports/FD001/copilot/knowledge_chunks.jsonl ./reports/FD001/copilot/knowledge_chunks.jsonl
COPY scripts/deployment_preflight.py ./scripts/deployment_preflight.py
RUN groupadd --gid 10001 aeron && useradd --uid 10001 --gid 10001 --create-home aeron && mkdir -p /app/.aeron /app/.copilot_index /app/data/raw /app/models && chown -R aeron:aeron /app/.aeron /app/.copilot_index
USER aeron
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).close()"
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
