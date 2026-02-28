"""
watcher.py — Real-time folder watcher
Drop a PDF/TXT/DOCX into the knowledge_base folder and it auto-ingests.
Run this alongside the API server: python watcher.py
"""

import os
import time
import logging
import requests
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("watcher")

KNOWLEDGE_FOLDER = Path(os.getenv("KNOWLEDGE_FOLDER", "./knowledge_base"))
API_BASE = f"http://localhost:{os.getenv('API_PORT', 8000)}"
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "change-me-in-production")
SUPPORTED = {".pdf", ".txt", ".docx"}


class KnowledgeFolderHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() not in SUPPORTED:
            return
        # Small delay to ensure file is fully written
        time.sleep(1)
        logger.info(f"📂 New file detected: {path.name} — ingesting...")
        try:
            resp = requests.post(
                f"{API_BASE}/ingest",
                json={"file_path": str(path.resolve())},
                headers={"x-admin-token": ADMIN_TOKEN},
                timeout=60
            )
            data = resp.json()
            logger.info(f"✅ Ingested: {data}")
        except Exception as e:
            logger.error(f"❌ Ingest failed: {e}")


def start():
    KNOWLEDGE_FOLDER.mkdir(parents=True, exist_ok=True)
    handler = KnowledgeFolderHandler()
    observer = Observer()
    observer.schedule(handler, str(KNOWLEDGE_FOLDER), recursive=False)
    observer.start()
    logger.info(f"👀 Watching folder: {KNOWLEDGE_FOLDER.resolve()}")
    try:
        while True:
            time.sleep(2)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    start()
