# Container image of the Evidence Aware NEI workbench.
# Python is the base because the server starts the pipeline with "python -m pipeline";
# the Node.js runtime is copied from the official Node image, so no package is built here.
FROM node:22-slim AS node

FROM python:3.13-slim
COPY --from=node /usr/local/bin/node /usr/local/bin/node
WORKDIR /app

# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY requirements-lock.txt ./
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY package.json ./
COPY backend ./backend
COPY frontend ./frontend
COPY pipeline ./pipeline
COPY data ./data
COPY artifacts ./artifacts

ENV HOST=0.0.0.0 PORT=4173 NEI_PYTHON=python PYTHONUNBUFFERED=1
EXPOSE 4173
RUN useradd --create-home nei && chown -R nei /app
USER nei
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:4173/api/health').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
CMD ["node", "backend/server.mjs"]
