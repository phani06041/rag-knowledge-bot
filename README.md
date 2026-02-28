# 🔮 RAG Knowledge Bot

A fully local, privacy-first **Retrieval-Augmented Generation (RAG)** chatbot. Upload PDFs, TXT, or DOCX files and ask questions — powered by Llama3 (or OpenAI), ChromaDB, and FastAPI.

---

## ✨ Features

- 📄 Upload PDFs, TXT, DOCX via drag & drop UI
- 🔍 Semantic search with ChromaDB vector store
- ⚡ Redis-powered response caching
- 🎯 Per-file filtering — lock queries to a specific document
- 🗂️ Auto-ingestion via folder watcher
- 🐳 Full Docker support
- 🔒 Admin token authentication
- 💬 Session memory per conversation

---

## 🗂️ Project Structure

```
rag-knowledge-bot/
├── api.py              # FastAPI backend
├── rag_engine.py       # Core RAG logic (embed, retrieve, generate)
├── chat.py             # Terminal chat interface
├── watcher.py          # Auto-ingest folder watcher
├── index.html          # Frontend UI
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start

### 1. Clone & configure

```bash
git clone https://github.com/YOUR_USERNAME/rag-knowledge-bot.git
cd rag-knowledge-bot

cp .env.example .env
# Edit .env with your keys
```

### 2. Run with Docker (recommended)

```bash
docker-compose up --build
```

### 3. Run locally

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python api.py                   # Start API on :8000
python watcher.py               # (Optional) auto-ingest folder watcher
```

Open `index.html` in your browser.

---

## ⚙️ Environment Variables

Copy `.env.example` to `.env` and fill in:

```env
OPENAI_API_KEY=your_key_here       # Or leave blank for local Llama3
ADMIN_TOKEN=change-me-in-production
API_PORT=8000
REDIS_URL=redis://localhost:6379
KNOWLEDGE_FOLDER=./knowledge_base
CHROMA_DB_PATH=./chroma_db
LLM_MODEL=gpt-4o                   # or llama3 via Ollama
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/query` | Ask a question |
| `POST` | `/upload` | Upload a file |
| `POST` | `/ingest` | Ingest file by path |
| `POST` | `/instruct` | Send admin instruction |
| `GET`  | `/stats` | Knowledge base stats |
| `DELETE` | `/session/{id}` | Clear a session |

---

## 🐳 Docker

```bash
# Start everything (API + Redis)
docker-compose up --build

# Stop
docker-compose down
```

---

## 📁 Adding Documents

**Option 1 — UI:** Drag & drop files into the sidebar

**Option 2 — Folder watcher:** Drop files into `knowledge_base/` folder (auto-ingested)

**Option 3 — API:**
```bash
curl -X POST http://localhost:8000/upload \
  -H "x-admin-token: your_token" \
  -F "file=@yourdoc.pdf"
```

---

## 🛠️ Built With

- [FastAPI](https://fastapi.tiangolo.com/) — Backend API
- [ChromaDB](https://www.trychroma.com/) — Vector database
- [LangChain](https://langchain.com/) — RAG pipeline
- [Redis](https://redis.io/) — Response caching
- [Sentence Transformers](https://www.sbert.net/) — Embeddings

---

## 👤 Author

**Phanindra AKA Maxx** — Built with ❤️ · Local & Free
