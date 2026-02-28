"""
chat.py — Terminal chat interface to test your RAG bot
Usage: python chat.py
"""

import os
import sys
import requests
from dotenv import load_dotenv

load_dotenv()

API_BASE = f"http://localhost:{os.getenv('API_PORT', 8000)}"
SESSION_ID = "cli-session"

print("\n🤖 RAG Bot — Terminal Chat")
print("=" * 40)
print("Commands: /clear (reset session) | /stats | /quit")
print("=" * 40 + "\n")

while True:
    try:
        user_input = input("You: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
        sys.exit(0)

    if not user_input:
        continue

    if user_input == "/quit":
        sys.exit(0)

    elif user_input == "/clear":
        requests.delete(
            f"{API_BASE}/session/{SESSION_ID}",
            headers={"x-admin-token": os.getenv("ADMIN_TOKEN", "change-me-in-production")}
        )
        print("🗑️  Session cleared.\n")
        continue

    elif user_input == "/stats":
        r = requests.get(
            f"{API_BASE}/stats",
            headers={"x-admin-token": os.getenv("ADMIN_TOKEN", "change-me-in-production")}
        )
        print(f"\n📊 Stats: {r.json()}\n")
        continue

    try:
        resp = requests.post(
            f"{API_BASE}/query",
            json={"question": user_input, "session_id": SESSION_ID},
            timeout=30
        )
        data = resp.json()
        cached_tag = " ⚡(cached)" if data.get("cached") else ""
        sources = data.get("sources", [])
        source_str = f"\n   📎 Sources: {', '.join(sources)}" if sources else ""
        print(f"\nBot{cached_tag}: {data['answer']}{source_str}\n")
    except Exception as e:
        print(f"❌ Error: {e}\n")
