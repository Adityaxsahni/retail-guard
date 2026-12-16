# Retail Guard store server: API + staff app/website + (optionally) the simulated store.
#   docker build -t retail-guard .
#   docker run -p 7860:7860 -e STAFF_PINS=admin:123456,supervisor:234567,cashier:345678 retail-guard
# No PyTorch in this image: the ST-GCN runs from models/stgcn_sim.npz (simulated cameras) or models/stgcn.npz
# (real cameras) in NumPy (edge/stgcn_np.py), ~200 MB RAM.
# Render: see render.yaml (PORT is set by the host).

# ---- 1. build the Next.js website + staff app to static files
FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
# Public address for canonical links / sitemap. Render passes RENDER_EXTERNAL_URL to the build.
ARG NEXT_PUBLIC_SITE_URL=""
ARG RENDER_EXTERNAL_URL=""
ENV NEXT_TELEMETRY_DISABLED=1
RUN NEXT_PUBLIC_SITE_URL="${NEXT_PUBLIC_SITE_URL:-$RENDER_EXTERNAL_URL}" npm run build

# ---- 2. the Python server
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 app
WORKDIR /app
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt
COPY --chown=app server/ server/
COPY --chown=app edge/ edge/
COPY --chown=app nlp/ nlp/
COPY --chown=app backend/ backend/
COPY --chown=app pos/ pos/
COPY --chown=app models/ models/
COPY --chown=app alembic.ini ./
COPY --from=web --chown=app /web/out web/out
USER app
ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PORT=7860 \
    DATABASE_URL=sqlite:////tmp/retailguard.db \
    REDIS_URL=fake \
    MEDIA_DIR=/tmp/media \
    FRONTEND_DIR=/app/web/out \
    LIVE_CAMERAS=full \
    LIVE_STORE=1 \
    HISTORY_DAYS=7
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"7860\")}/api/health')"
CMD ["python", "-m", "server.live"]
