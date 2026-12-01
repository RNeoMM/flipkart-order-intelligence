FROM node:24-bookworm-slim AS web
WORKDIR /build
COPY frontend-react/package.json frontend-react/package-lock.json ./
RUN npm ci
COPY frontend-react/ ./
RUN VITE_API_URL=/ npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
    GEMINI_ENABLED=0 HOME=/home/app
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app
COPY requirements-torch.txt requirements-deploy.txt ./
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements-torch.txt \
    && python -m pip install -r requirements-deploy.txt \
    && python -m pip check
COPY --chown=app:app backend/ backend/
COPY --chown=app:app part1/ part1/
COPY --chown=app:app part2/ part2/
COPY --chown=app:app part3/ part3/
COPY --chown=app:app reports/ reports/
COPY --from=web --chown=app:app /build/dist/ frontend-react/dist/
USER app
EXPOSE 7860
CMD ["sh", "-c", "exec python -m uvicorn backend.deploy:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
