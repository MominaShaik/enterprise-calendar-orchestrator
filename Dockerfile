# ---------------------------------------------------------------------------
# Stage 1 – dependency installation
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS deps

WORKDIR /build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


# ---------------------------------------------------------------------------
# Stage 2 – runtime image
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# Keeps stdout / stderr unbuffered so container logs are streamed immediately.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Tell the agent where to store its SQLite checkpoint database.
    STATE_DB_PATH=/workspace/state_db.sqlite \
    # Tell vector_service where to persist the ChromaDB collection.
    CHROMA_DB_PATH=/workspace/chroma_db

WORKDIR /app

# Copy only the installed packages from the builder stage – keeps the final
# image lean and avoids re-downloading packages on every code change.
COPY --from=deps /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=deps /usr/local/bin /usr/local/bin

# Application source.
COPY app/ ./app/

# ---------------------------------------------------------------------------
# Persistent volume for the SQLite checkpoint database
# ---------------------------------------------------------------------------
# Docker will create an anonymous volume at this path automatically when the
# container starts without an explicit ``-v`` mount.  To use a named volume
# (strongly recommended for production) run:
#
#   docker volume create academic_agent_state
#   docker run -v academic_agent_state:/workspace ...
#
# The /workspace directory must exist before the server starts so that the
# Python path resolution in agent.py detects it and writes state_db.sqlite
# there instead of falling back to the project root.
RUN mkdir -p /workspace /workspace/chroma_db
VOLUME ["/workspace"]

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
