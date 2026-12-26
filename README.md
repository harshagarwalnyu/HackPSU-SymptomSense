# SymptomSense

**A multi-agent, confidence-aware medical diagnostic assistant — built at HackPSU.**

Team: most of the code was written by [Ashish-Reddy-T](https://github.com/Ashish-Reddy-T), with [harshagarwalnyu](https://github.com/harshagarwalnyu).

SymptomSense analyzes text, image, and voice symptom input through a LangGraph-orchestrated pipeline of specialized agents (vision, retrieval, web search, synthesis, confidence verification) and reports a transparent, multi-dimensional confidence score instead of a single overconfident answer. Low-confidence cases are automatically flagged for human-in-the-loop (HITL) review.

> This is a hackathon prototype. It is not a medical device and must not be used for real diagnosis.
> It gives no medical advice. In an emergency, call your local emergency number.

## Features

- **Multi-modal input** — text symptom queries, medical images (e.g. chest X-rays), and voice (speech-to-text).
- **Agentic pipeline** — LangGraph state machine routing between vision analysis, RAG document retrieval, live web search, and answer synthesis.
- **Confidence scoring** — weights RAG retrieval scores with image and LLM terms. The image (0.85) and LLM (0.75) terms are fixed placeholders, not measured model confidence. Answers with no retrieved evidence are always rated low.
- **Human-in-the-loop safety** — responses below a configurable confidence threshold are queued for expert review (`data/hitl_queue/`, relative to where the server starts).
- **Hybrid knowledge retrieval** — Qdrant vector search over ingested medical literature, with a web search fallback (Brave if a key is set, otherwise DuckDuckGo) when retrieval finds nothing. The query text is sent to that service.
- **Text-to-speech** — Kokoro-based voice output for responses.
- **Observability** — structured logging (`structlog`) and Prometheus metrics exposed at `/metrics`.

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI, Uvicorn, Pydantic v2 |
| Orchestration | LangGraph, LangChain |
| LLM | Google Gemini (`google-generativeai`) if a key is set, otherwise local Ollama |
| Vector store | Qdrant |
| Document parsing | Docling (primary), Unstructured (fallback) |
| Vision | PyTorch / torchvision / transformers (ViT for chest X-ray classification) |
| Embeddings / reranking | sentence-transformers (cross-encoder) |
| Speech | faster-whisper (STT), Kokoro (TTS) |
| Web search | Brave Search API, DuckDuckGo fallback |
| Frontend | Vanilla JS, HTML5/CSS3, Web Speech API |
| Ops | Docker Compose, Prometheus, structlog |

## Project Structure

```
backend/          FastAPI app (app/), pyproject.toml, requirements
frontend/         Static JS/HTML/CSS client
scripts/          Ingestion, warm-start, metrics, verification scripts
tests/            pytest suite
docker/           Dockerfiles + entrypoints for backend/frontend/ollama
infra/            ngrok and Qdrant config
```

## Setup

### Prerequisites

- Python 3.11+
- A Gemini API key, or a local [Ollama](https://ollama.com) server — see `.env.example`
- Image analysis always uses an Ollama vision model
- Optional: Brave Search API key for live web search fallback

### Install

```bash
git clone https://github.com/harshagarwalnyu/HackPSU-SymptomSense.git
cd HackPSU-SymptomSense
cp .env.example .env   # fill in GEMINI_API_KEY and any optional keys

pip install uv
uv pip install -r requirements.txt --system
```

### Run (local)

```bash
# Terminal 1 — backend
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 — frontend
cd frontend && python -m http.server 3000
```

Or with the provided `Makefile`:

```bash
make setup   # install backend deps via uv
make dev     # run the backend with reload
make run     # docker compose up --build
```

### Run (Docker)

```bash
docker compose up --build
```

## Usage

- Health check: `GET http://localhost:8000/health`
- Main inference: `POST http://localhost:8000/api/process_input`
- Speech-to-text: `POST http://localhost:8000/api/stt`
- Text-to-speech: `POST http://localhost:8000/api/tts`
- Metrics: `GET http://localhost:8000/metrics`

Ingest the medical knowledge base before running RAG queries:

```bash
python scripts/ingest_data.py   # reads data/knowledge_base/*.pdf
```

Ingestion writes to `data/qdrant_db`. Set `QDRANT_MODE=disk` so the API reads it; the default in-memory store starts empty.

Warm models ahead of a demo to avoid cold starts:

```bash
python scripts/warm_start.py
```

## Testing

```bash
pytest tests/test_safety.py   # offline; CI runs this
pytest tests/                 # also includes manual checks that use the network
```

## License

MIT — see [LICENSE](LICENSE).
