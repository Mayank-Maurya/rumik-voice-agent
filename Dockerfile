FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app

# git: pyproject pulls livekit-agents + the rumik plugin from a git fork
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --frozen --no-dev

# Production worker — dials out to LiveKit Cloud, no inbound ports
CMD ["uv", "run", "--no-sync", "src/agent.py", "start"]
