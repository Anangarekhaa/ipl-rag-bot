# News RAG Bot

A Retrieval-Augmented Generation (RAG) assistant focused on IPL/news queries. The system routes queries to SQL, vector search, or live web search and synthesizes answers using an LLM when needed. Frontend is a small React chat UI that talks to the FastAPI backend.

---

## 🏗️ Architecture Overview

```
┌──────────────────────────────┐
│         React Frontend       │
└──────────────┬───────────────┘
               │ HTTP (POST /chat)
┌──────────────▼───────────────┐
│         FastAPI Backend      │
│ intent_router -> agents ->   │
│ response_agent (LLM synth)   │
└──────┬──────┬─────┬──────────┘
       │      │     │
  ┌────▼─┐  ┌─▼────┐┌─────────┐
  │ MySQL │  │Pinecone││ Web API │
  └──┬────┘  └──┬────┘└─────────┘
     │          │
  ┌──▼──┐     ┌─▼────┐
  │ Redis│     │BM25  │
  └─────┘     └──────┘
```

Key components:
- `intent_router`: classifies queries into `sql`, `vector`, `web`, or `hybrid`.
- `sql_agent`: converts NL → SQL and runs queries against MySQL.
- `vector_agent`: embeds queries and searches Pinecone + BM25 fusion.
- `web_agent`: performs live web search for current queries.
- `response_agent`: synthesizes a final answer (uses Cohere in this repo).

---

## ⚙️ Core Backend Concepts

- Hybrid routing: classify intent and run the appropriate agent(s).
- Caching: Redis stores recent query results to reduce repeat work.
- RAG: use Pinecone for vector retrieval and BM25 for lexical matches,
  then fuse results before synthesis.
- Safe SQL: use schema-driven prompts to generate SQL (validate before execution).

---

## 🔄 Workflow

1. Client posts `{ "message": "..." }` to `/chat`.
2. `intent_router` classifies intent.
3. Run the selected agent(s): `sql_agent`, `vector_agent`, or `web_agent`.
4. `response_agent` formats/synthesizes the final answer and returns it.

---

## 🗄️ Data Model (high level)

- MySQL: structured tables such as `matches`, `players`, `teams`, `player_stats` (see `backend/config.py` for `SQL_TABLE_NAMES`).
- Pinecone: indexed text chunks with metadata `{ text, source, title }`.

---

## 🔁 Example: Chat Request

Request
```json
POST /chat
{ "message": "Who scored the most runs in IPL 2023?" }
```

Response (example)
```json
{
  "response": "Player X scored the most runs in IPL 2023 with 600 runs.",
  "source": "SQL",
  "confidence": "HIGH",
  "cached": false
}
```

---

## 🛠️ Tech Stack

- Python 3.10+ (FastAPI, Uvicorn)
- Cohere (LLM/chat), sentence-transformers (embeddings)
- Pinecone (vector DB)
- MySQL (structured data)
- Redis (cache)
- React (frontend)

---

## 🖥️ Frontend

The frontend is a small React chat app in `frontend/` that POSTs to the backend `/chat` endpoint. Update `frontend/src/ChatApp.jsx` if the backend URL differs.

---

## 🚀 Run Full System (local)

### Backend

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
# edit backend/.env and set secrets
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Health-check: `http://localhost:8000/health`

### Frontend

```bash
cd frontend
npm install
npm start
```

The frontend expects the backend at `http://localhost:8000` by default.

---

## 📥 Ingesting Data

Use functions in `backend/ingestion/ingestion_scripts.py`:
- `ingest_wikipedia_data(pages)` — ingest Wikipedia pages into Pinecone.
- `ingest_ipl_csv_data(filepath)` — ingest CSV-derived summaries into Pinecone.

Run them after configuring `backend/.env` and installing dependencies.

---

## 📁 Project Structure

```
news_rag_bot/
├── backend/
│   ├── agents/          # intent_router, sql_agent, vector_agent, web_agent, response_agent
│   ├── tools/           # sql_tool, pinecone_tool, bm25_tool, web_search_tool
│   ├── cache/           # redis cache wrapper
│   ├── ingestion/       # data ingestion scripts
│   └── main.py          # FastAPI app entry
├── frontend/            # React chat UI
├── README.md
└── backend/.env.example
```

---

## ✅ Highlights

- Hybrid intent routing (SQL / Vector / Web)
- RAG with Pinecone + BM25 fusion
- Caching with Redis

---
