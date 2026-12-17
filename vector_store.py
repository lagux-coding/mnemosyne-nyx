"""Upload Markdown articles to an OpenAI Vector Store via API."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

CHUNK_SIZE_TOKENS = 600
CHUNK_OVERLAP_TOKENS = 150
CHUNKING_STRATEGY = {
    "type": "static",
    "static": {
        "max_chunk_size_tokens": CHUNK_SIZE_TOKENS,
        "chunk_overlap_tokens": CHUNK_OVERLAP_TOKENS,
    },
}


def get_client() -> OpenAI:
    """Create an OpenAI client using API key from environment or .env."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY (or API_KEY) in environment.")
    return OpenAI(api_key=api_key)


def upload_markdown_file(client: OpenAI, vector_store_id: str, file_path: Path):
    """Upload a single Markdown file to OpenAI and attach it to the Vector Store."""
    with file_path.open("rb") as f:
        uploaded = client.files.create(file=f, purpose="assistants")

    vs_file = client.vector_stores.files.create_and_poll(
        vector_store_id=vector_store_id,
        file_id=uploaded.id,
        chunking_strategy=CHUNKING_STRATEGY,
    )
    return vs_file


if __name__ == "__main__":
    client = get_client()
    vector_store_id = os.getenv("VECTOR_STORE_ID")
    if not vector_store_id:
        raise ValueError("Missing VECTOR_STORE_ID in environment.")

    sample_files = sorted(Path("data/articles").glob("*.md"))
    if not sample_files:
        raise FileNotFoundError("No .md files found in data/articles/. Run scraper.py first.")

    test_file = sample_files[0]
    print(f"Uploading test file: {test_file.name}")

    result = upload_markdown_file(client, vector_store_id, test_file)
    print(f"File ID     : {result.id}")
    print(f"Status      : {result.status}")
    print(f"Usage bytes : {result.usage_bytes}")
    print(f"Last error  : {result.last_error}")
