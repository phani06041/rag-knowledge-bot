"""
rag_engine.py — Optimized for Apple M2 Mac
- Lazy loading (fast startup)
- Smaller, faster embedding model
- Response streaming ready
- Thread-safe session management
"""

import os
import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Optional
from datetime import datetime
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.WARNING)  # Less log noise
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ─────────────────────────────────────────────
# CACHE
# ─────────────────────────────────────────────
class CacheManager:
    def __init__(self):
        self.ttl = int(os.getenv("CACHE_TTL_SECONDS", 3600))
        self._memory_cache: dict = {}
        self._lock = threading.Lock()
        self._redis = None
        try:
            import redis
            r = redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"), socket_connect_timeout=1)
            r.ping()
            self._redis = r
            logger.info("✅ Redis cache connected")
        except Exception:
            logger.info("⚠️  Using in-memory cache")

    def _key(self, text: str) -> str:
        return "rag:" + hashlib.md5(text.lower().strip().encode()).hexdigest()

    def get(self, question: str) -> Optional[str]:
        k = self._key(question)
        if self._redis:
            val = self._redis.get(k)
            return val.decode() if val else None
        with self._lock:
            entry = self._memory_cache.get(k)
            if entry and (datetime.now().timestamp() - entry["ts"]) < self.ttl:
                return entry["val"]
        return None

    def set(self, question: str, answer: str):
        k = self._key(question)
        if self._redis:
            self._redis.setex(k, self.ttl, answer)
        else:
            with self._lock:
                self._memory_cache[k] = {"val": answer, "ts": datetime.now().timestamp()}

    def invalidate_all(self):
        if self._redis:
            for key in self._redis.scan_iter("rag:*"):
                self._redis.delete(key)
        else:
            with self._lock:
                self._memory_cache.clear()


# ─────────────────────────────────────────────
# DOCUMENT INGESTION
# ─────────────────────────────────────────────
class DocumentIngester:
    SUPPORTED = {".pdf", ".txt", ".docx"}

    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 80):
        # Smaller chunks = faster embedding + more precise retrieval
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load(self, file_path: str):
        from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
        from langchain.schema import Document

        ext = Path(file_path).suffix.lower()
        if not ext or ext not in self.SUPPORTED:
            return []

        loaders = {".pdf": PyPDFLoader, ".txt": TextLoader, ".docx": Docx2txtLoader}
        try:
            docs = loaders[ext](file_path).load()
            for doc in docs:
                doc.metadata["source_file"] = Path(file_path).name
                doc.metadata["ingested_at"] = datetime.now().isoformat()
            chunks = self.splitter.split_documents(docs)
            logger.info(f"📄 {Path(file_path).name} → {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Failed to load {file_path}: {e}")
            return []


# ─────────────────────────────────────────────
# VECTOR STORE — one collection per file
# ─────────────────────────────────────────────
class VectorStoreManager:
    def __init__(self):
        self.db_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
        self._ingested_files: set = self._load_registry()
        self._stores: dict = {}   # file_name -> Chroma store
        self._embeddings = None
        self._lock = threading.Lock()

    def _get_embeddings(self):
        if self._embeddings is None:
            logger.info("Loading embeddings model...")
            from langchain_community.embeddings import HuggingFaceEmbeddings
            self._embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2",
                model_kwargs={"device": "mps"},
                encode_kwargs={"normalize_embeddings": True, "batch_size": 64}
            )
            logger.info("Embeddings loaded on MPS (Metal)")
        return self._embeddings

    def _collection_name(self, file_name: str) -> str:
        # Safe collection name from filename
        import re
        return "rag_" + re.sub(r'[^a-z0-9]', '_', file_name.lower())[:40]

    def _get_store(self, file_name: str):
        if file_name not in self._stores:
            from langchain_community.vectorstores import Chroma
            self._stores[file_name] = Chroma(
                persist_directory=self.db_path,
                embedding_function=self._get_embeddings(),
                collection_name=self._collection_name(file_name)
            )
        return self._stores[file_name]

    def _load_registry(self) -> set:
        reg = Path(self.db_path) / "ingested.json"
        if reg.exists():
            return set(json.loads(reg.read_text()))
        return set()

    def _save_registry(self):
        reg = Path(self.db_path) / "ingested.json"
        reg.parent.mkdir(parents=True, exist_ok=True)
        reg.write_text(json.dumps(list(self._ingested_files)))

    def add_documents(self, docs, file_name: str):
        if not docs:
            return
        with self._lock:
            self._get_store(file_name).add_documents(docs)
            self._ingested_files.add(file_name)
            self._save_registry()
        logger.info(f"Stored {len(docs)} chunks for {file_name}")

    def is_ingested(self, file_name: str) -> bool:
        return file_name in self._ingested_files

    def as_retriever(self, file_filter=None):
        from langchain.schema import BaseRetriever
        from langchain.schema import Document
        from langchain_core.callbacks import CallbackManagerForRetrieverRun
        from typing import List

        if file_filter and file_filter in self._ingested_files:
            # Search only the specific file's collection
            return self._get_store(file_filter).as_retriever(
                search_type="mmr",
                search_kwargs={"k": 4, "fetch_k": 16}
            )

        # Search all files — merge results
        files = list(self._ingested_files)
        if not files:
            return self._get_embeddings()

        class MultiRetriever(BaseRetriever):
            stores: dict
            k: int = 4

            def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
                all_docs = []
                per_file = max(2, self.k // len(self.stores))
                for fname, store in self.stores.items():
                    try:
                        docs = store.similarity_search(query, k=per_file)
                        all_docs.extend(docs)
                    except:
                        pass
                return all_docs[:self.k * 2]

        return MultiRetriever(stores={f: self._get_store(f) for f in files})

    def smart_retriever(self, question: str):
        """Auto-detect which file is most relevant."""
        files = list(self._ingested_files)
        if len(files) <= 1:
            f = files[0] if files else None
            return self.as_retriever(file_filter=f), f

        q_lower = question.lower()

        # Step 1: keyword match on filename
        scores = {}
        for f in files:
            name_clean = f.lower().replace(".pdf","").replace(".docx","").replace(".txt","").replace("_"," ").replace("-"," ")
            words = [w for w in name_clean.split() if len(w) > 2]
            scores[f] = sum(1 for w in words if w in q_lower)

        best = max(scores, key=scores.get)
        if scores[best] > 0:
            logger.info(f"Routing to: {best} (keyword)")
            return self.as_retriever(file_filter=best), best

        # Step 2: semantic vote — query each collection, pick winner
        try:
            file_scores = {}
            for f in files:
                docs = self._get_store(f).similarity_search(question, k=3)
                if docs:
                    # Use similarity of top doc as score
                    file_scores[f] = len(docs)
            if file_scores:
                winner = max(file_scores, key=file_scores.get)
                logger.info(f"Routing to: {winner} (semantic)")
                return self.as_retriever(file_filter=winner), winner
        except Exception as e:
            logger.warning(f"Routing fallback: {e}")

        return self.as_retriever(), None

    def get_stats(self) -> dict:
        total = 0
        for f in self._ingested_files:
            try:
                total += self._get_store(f)._collection.count()
            except:
                pass
        return {
            "total_files": len(self._ingested_files),
            "files": list(self._ingested_files),
            "total_chunks": total
        }


# ─────────────────────────────────────────────
# CONVERSATION SESSION
# ─────────────────────────────────────────────
class ConversationSession:
    def __init__(self, session_id: str, chain, vector_store=None, file_filter=None):
        self.session_id = session_id
        self.chain = chain
        self.vector_store = vector_store
        self._file_filter = file_filter
        self.history = []
        self.lock = threading.Lock()

    def ask(self, question: str) -> dict:
        with self.lock:
            # Use explicit file filter if set, otherwise smart route
            if self.vector_store:
                if self._file_filter:
                    retriever = self.vector_store.as_retriever(file_filter=self._file_filter)
                    self.chain.retriever = retriever
                else:
                    retriever, matched_file = self.vector_store.smart_retriever(question)
                    self.chain.retriever = retriever

            result = self.chain.invoke({"question": question})
            answer = result["answer"]
            sources = list({
                doc.metadata.get("source_file", "unknown")
                for doc in result.get("source_documents", [])
            })
            self.history.append({"role": "user", "content": question})
            self.history.append({"role": "assistant", "content": answer})
            return {"answer": answer, "sources": sources}


# ─────────────────────────────────────────────
# MAIN RAG ENGINE
# ─────────────────────────────────────────────
class RAGEngine:
    def __init__(self):
        from langchain_community.llms import Ollama

        ollama_model = os.getenv("OLLAMA_MODEL", "llama3")
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        logger.info(f"🦙 Connecting to Ollama ({ollama_model})")
        self.llm = Ollama(
            model=ollama_model,
            base_url=ollama_url,
            temperature=0.1,           # Lower = more focused answers
            num_ctx=2048,              # Smaller context = faster
            num_predict=512,           # Max tokens per response
            repeat_penalty=1.1,
        )

        self.ingester = DocumentIngester(
            chunk_size=int(os.getenv("CHUNK_SIZE", 600)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 80))
        )
        self.vector_store = VectorStoreManager()
        self.cache = CacheManager()
        self.sessions: dict[str, ConversationSession] = {}
        self._sessions_lock = threading.Lock()

        # Background ingestion — don't block startup
        threading.Thread(target=self._ingest_folder_on_startup, daemon=True).start()
        logger.info("🚀 RAG Engine ready (background ingestion started)")

    def _ingest_folder_on_startup(self):
        folder = Path(os.getenv("KNOWLEDGE_FOLDER", "./knowledge_base"))
        folder.mkdir(parents=True, exist_ok=True)
        for f in folder.iterdir():
            if f.is_file() and f.suffix.lower() in DocumentIngester.SUPPORTED:
                if not self.vector_store.is_ingested(f.name):
                    docs = self.ingester.load(str(f))
                    self.vector_store.add_documents(docs, f.name)

    def ingest_file(self, file_path: str) -> dict:
        name = Path(file_path).name
        if self.vector_store.is_ingested(name):
            return {"status": "already_ingested", "file": name}
        docs = self.ingester.load(file_path)
        self.vector_store.add_documents(docs, name)
        self.cache.invalidate_all()
        return {"status": "ingested", "file": name, "chunks": len(docs)}

    def _get_or_create_session(self, session_id: str, file_filter: str = None) -> ConversationSession:
        with self._sessions_lock:
            # If file_filter changed, create new session
            existing = self.sessions.get(session_id)
            if existing and hasattr(existing, '_file_filter') and existing._file_filter != file_filter:
                del self.sessions[session_id]
            if session_id not in self.sessions:
                from langchain.memory import ConversationBufferWindowMemory
                from langchain.chains import ConversationalRetrievalChain
                memory = ConversationBufferWindowMemory(
                    k=6,  # Reduced from 10 — faster, less RAM
                    memory_key="chat_history",
                    return_messages=True,
                    output_key="answer"
                )
                chain = ConversationalRetrievalChain.from_llm(
                    llm=self.llm,
                    retriever=self.vector_store.as_retriever(),
                    memory=memory,
                    return_source_documents=True,
                    verbose=False
                )
                self.sessions[session_id] = ConversationSession(session_id, chain)
            return self.sessions[session_id]

    def _is_general_question(self, question: str) -> bool:
        """Detect casual/general questions that don't need document lookup."""
        q = question.lower().strip()
        general_patterns = [
            "how are you", "what are you", "who are you", "what can you do",
            "hello", "hi ", "hey ", "good morning", "good evening", "good night",
            "thank you", "thanks", "bye", "goodbye", "what's up", "sup ",
            "how do you", "are you", "do you", "can you help",
        ]
        return any(q.startswith(p) or p in q for p in general_patterns)

    def query(self, question: str, session_id: str = "default",
              skip_cache: bool = False, file_filter: str = None) -> dict:
        # Handle general chitchat without hitting the vector store
        if self._is_general_question(question):
            from langchain_community.llms import Ollama
            quick_answer = self.llm(question)
            return {"answer": quick_answer, "sources": [], "cached": False}

        if not skip_cache:
            cached = self.cache.get(question)
            if cached:
                logger.info("⚡ Cache hit")
                return {"answer": cached, "sources": [], "cached": True}

        session = self._get_or_create_session(session_id, file_filter=file_filter)
        result = session.ask(question)
        self.cache.set(question, result["answer"])
        result["cached"] = False
        return result

    def add_instruction(self, instruction: str, session_id: str = "default") -> dict:
        session = self._get_or_create_session(session_id)
        result = session.ask(f"[SYSTEM INSTRUCTION — follow this going forward]: {instruction}")
        return {"status": "instruction_applied", "session": session_id}

    def get_stats(self) -> dict:
        return {
            "knowledge_base": self.vector_store.get_stats(),
            "active_sessions": len(self.sessions),
            "cache_type": "redis" if self.cache._redis else "in-memory",
            "llm": os.getenv("OLLAMA_MODEL", "llama3"),
            "embeddings": "HuggingFace all-MiniLM-L6-v2 (MPS/Metal)"
        }

    def clear_session(self, session_id: str):
        with self._sessions_lock:
            self.sessions.pop(session_id, None)
