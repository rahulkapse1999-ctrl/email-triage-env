# ── Base image ────────────────────────────────────────────────────────────────
FROM python:3.11-slim

# Hugging Face Spaces requires the app to listen on port 7860
EXPOSE 7860

# ── System deps ───────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy source ───────────────────────────────────────────────────────────────
COPY . .

# ── Health check ──────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s \
    CMD curl -f http://localhost:7860/health || exit 1

# ── Launch the API server ─────────────────────────────────────────────────────
CMD ["python", "server.py"]
