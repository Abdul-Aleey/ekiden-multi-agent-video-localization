# Single-stage: no frontend build needed, frontend/ is plain HTML/CSS/JS.
FROM python:3.11-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY api/ ./api/
COPY frontend/ ./frontend/

# Cloud Run injects PORT; api.server:app mounts frontend/ and creates
# uploads/outputs relative to this WORKDIR via backend/config.py PROJECT_ROOT.
ENV PORT=8080
CMD ["sh", "-c", "uvicorn api.server:app --host 0.0.0.0 --port ${PORT}"]
