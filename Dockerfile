FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd --create-home --uid 10001 shield

# Set --build-arg INSTALL_COPILOT=1 to add torch/transformers/sentence-transformers
# for dense retrieval and the optional local LLM. The default image stays light
# and serves the Copilot with BM25 retrieval + extractive answers.
ARG INSTALL_COPILOT=0
COPY requirements.txt requirements-copilot.txt ./
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ "$INSTALL_COPILOT" = "1" ]; then pip install --no-cache-dir -r requirements-copilot.txt; fi

COPY app ./app
COPY artifacts ./artifacts
COPY data/copilot_corpus ./data/copilot_corpus
RUN chown -R shield:shield /app
USER shield

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT', '8000'))"

# Hosts such as Render inject PORT; default to 8000 for local Docker runs.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
