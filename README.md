# rumik-voice-agent

Real-time voice agent on LiveKit. Local STT + LLM via vLLM, rumik cloud TTS,
LiveKit-native VAD and turn-taking.

Pipeline: mic → silero VAD → Qwen3-ASR (STT) → Qwen2.5-3B (LLM) → rumik muga (TTS)

## Requirements

- GPU box (12 GB+) on your LAN with Docker + NVIDIA Container Toolkit
- `uv` on the machine running the agent
- A LiveKit Cloud project and a rumik API key

## 1. Backend (GPU box)

Build a vLLM image with audio support:

```dockerfile
# Dockerfile
FROM vllm/vllm-openai:latest
RUN pip install --no-cache-dir av soundfile librosa
```
```bash
docker build -t voiceai-vllm:audio .
```

Start the LLM (:8001):
```bash
docker run -d --name voiceai-llm --runtime nvidia --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface -p 8001:8001 --ipc=host \
  voiceai-vllm:audio Qwen/Qwen2.5-3B-Instruct \
  --host 0.0.0.0 --port 8001 --gpu-memory-utilization 0.55 --max-model-len 4096 --max-num-seqs 8
```

Then the STT (:8002):
```bash
docker run -d --name voiceai-stt --runtime nvidia --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface -p 8002:8002 --ipc=host \
  voiceai-vllm:audio Qwen/Qwen3-ASR-0.6B \
  --host 0.0.0.0 --port 8002 --gpu-memory-utilization 0.3 --max-model-len 2048 --max-num-seqs 4 --enforce-eager
```

Verify: `curl http://<gpu-ip>:8001/v1/models` and `http://<gpu-ip>:8002/v1/models`.

## 2. Agent (your machine)

Create `.env.local`:
```
LIVEKIT_URL=wss://<your>.livekit.cloud
LIVEKIT_API_KEY=...
LIVEKIT_API_SECRET=...
RUMIK_API_KEY=...
PROCESSING_ENGINE_HOST=<gpu-box-lan-ip>
```

Install and run:
```bash
uv sync
uv run src/agent.py console
```

Talk to it in the terminal. Per-turn latency prints after each reply.

## Notes

- Start the LLM before the STT — VRAM is tight on 12 GB.
- If the STT container OOMs, run the LLM as `Qwen/Qwen2.5-3B-Instruct-AWQ` (~2 GB instead of ~6).
- Everything is local except rumik TTS (cloud). Console mode keeps audio local.
```