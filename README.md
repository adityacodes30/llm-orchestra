# LLM Orchestra

Multi-model AI discussion system where 3+ language models (OpenAI, Claude, Gemini) conduct structured debates and produce consensus analysis.

## Overview

LLM Orchestra orchestrates conversations between multiple AI models, each bringing different reasoning patterns to analyze complex topics (legal, technical, policy). The system produces a consolidated consensus output with full transcript logging.

## Features

- **Multi-Model Orchestration** — Configurable round-robin discussion between OpenAI GPT-4, Anthropic Claude, and Google Gemini
- **Document Ingestion** — Upload PDF, DOCX, TXT, images, and spreadsheets for analysis context
- **Web Search Integration** — Models can request web searches mid-discussion for fact verification
- **Live Conversation Stream** — Watch the discussion unfold in real-time via SSE
- **Transcript Export** — Full conversation export in Markdown, JSON, or plain text
- **Consensus Engine** — Final synthesis summarizing agreements, disagreements, and conclusions

## Architecture

```
┌────────────────────────────────────────────────────┐
│                  FastAPI Server                      │
│          /discuss  /upload  /transcript              │
├───────────┬────────────┬────────────┬──────────────-┤
│           │            │            │                │
│  Document │   Search   │  Orchestra │  Transcript   │
│  Parser   │  Service   │   Engine   │   Manager     │
│           │            │            │                │
│  PDF/DOCX │  (DuckDuck │ ┌────────┐ │  MD/JSON/TXT  │
│  TXT/HTML │   Go API)  │ │ GPT-4  │ │               │
│           │            │ │ Claude │ │               │
│           │            │ │ Gemini │ │               │
│           │            │ └────────┘ │               │
└───────────┴────────────┴────────────┴───────────────┘
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set API keys
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
export GOOGLE_API_KEY=AI...

# Run the server
uvicorn app.main:app --reload

# Run example discussion (uses mock models if no API keys set)
python -m app.examples.run_discussion
```

## API Endpoints

### POST /discuss
Start a multi-model discussion on a topic.

```json
{
  "topic": "Analyze the enforceability of non-compete clauses in remote work",
  "models": ["gpt-4", "claude", "gemini"],
  "num_rounds": 3,
  "document_context": "optional base64 document content",
  "enable_web_search": true
}
```

### POST /upload
Upload a document for analysis context.

### GET /transcript/{discussion_id}
Retrieve the full transcript in specified format (md, json, txt).

### GET /discussions
List all discussions with metadata.

## How It Works

1. **Topic Introduction**: The user provides a topic and optional document context
2. **Round-Robin Discussion**: Each model takes turns analyzing the topic, responding to previous points
3. **Web Search**: Models can flag claims for web verification mid-discussion
4. **Consensus Synthesis**: After all rounds, a designated model produces a consensus summary
5. **Transcript**: Full conversation logged with timestamps, model IDs, and metadata

## Project Structure

```
├── app/
│   ├── main.py              # FastAPI application
│   ├── orchestra.py          # Core multi-model orchestration engine
│   ├── document_parser.py    # Document ingestion (PDF, DOCX, TXT, etc.)
│   ├── search.py             # Web search integration
│   ├── transcript.py         # Transcript management and export
│   ├── models/
│   │   └── schemas.py        # Pydantic models
│   └── examples/
│       └── run_discussion.py # Example discussion
├── tests/
│   └── test_orchestra.py     # Tests
├── requirements.txt
└── README.md
```
