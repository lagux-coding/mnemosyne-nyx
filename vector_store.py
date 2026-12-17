from __future__ import annotations

import logging
import math
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import NotFoundError, OpenAI

CHUNK_SIZE_TOKENS = 600
CHUNK_OVERLAP_TOKENS = 150
CHARS_PER_TOKEN_ESTIMATE = 4
CHUNKING_STRATEGY = {
    "type": "static",
    "static": {
        "max_chunk_size_tokens": CHUNK_SIZE_TOKENS,
        "chunk_overlap_tokens": CHUNK_OVERLAP_TOKENS,
    },
}

logger = logging.getLogger(__name__)


def estimate_chunks(text: str) -> int:
    """Estimate chunk count from text length using configured token size and overlap."""
    if not text:
        return 0
    estimated_tokens = max(1, math.ceil(len(text) / CHARS_PER_TOKEN_ESTIMATE))
    if estimated_tokens <= CHUNK_SIZE_TOKENS:
        return 1
    step = CHUNK_SIZE_TOKENS - CHUNK_OVERLAP_TOKENS
    return 1 + math.ceil((estimated_tokens - CHUNK_SIZE_TOKENS) / step)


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


def upload_markdown_files(
    client: OpenAI,
    vector_store_id: str,
    file_paths: list[Path],
) -> tuple[dict[str, str], int]:
    """Upload multiple Markdown files and attach them in a Vector Store batch."""
    uploaded_map: dict[str, str] = {}
    estimated_total_chunks = 0

    for idx, file_path in enumerate(file_paths, start=1):
        text = file_path.read_text(encoding="utf-8")
        estimated_total_chunks += estimate_chunks(text)

        with file_path.open("rb") as f:
            uploaded = client.files.create(file=f, purpose="assistants")
        uploaded_map[file_path.name] = uploaded.id

        if idx % 50 == 0 or idx == len(file_paths):
            logger.info("Uploaded raw files: %d/%d", idx, len(file_paths))

    file_ids = list(uploaded_map.values())
    if file_ids:
        logger.info("Attaching %d files to Vector Store %s...", len(file_ids), vector_store_id)
        batch = client.vector_stores.file_batches.create_and_poll(
            vector_store_id=vector_store_id,
            file_ids=file_ids,
            chunking_strategy=CHUNKING_STRATEGY,
        )
        vs = client.vector_stores.retrieve(vector_store_id)
        logger.info(
            "Batch status=%s | completed=%d failed=%d total=%d | estimated_chunks=%d | store_usage_bytes=%d",
            batch.status,
            batch.file_counts.completed,
            batch.file_counts.failed,
            batch.file_counts.total,
            estimated_total_chunks,
            vs.usage_bytes,
        )

    return uploaded_map, estimated_total_chunks


def remove_markdown_file(client: OpenAI, vector_store_id: str, file_id: str) -> None:
    """Detach a file from the Vector Store and delete the underlying OpenAI file."""
    try:
        client.vector_stores.files.delete(vector_store_id=vector_store_id, file_id=file_id)
    except NotFoundError:
        logger.warning("File %s already absent from Vector Store %s", file_id, vector_store_id)

    try:
        client.files.delete(file_id)
    except NotFoundError:
        logger.warning("Raw file %s already deleted on OpenAI", file_id)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    client = get_client()
    vector_store_id = os.getenv("VECTOR_STORE_ID")
    if not vector_store_id:
        raise ValueError("Missing VECTOR_STORE_ID in environment.")

    article_files = sorted(Path("data/articles").glob("*.md"))
    if not article_files:
        raise FileNotFoundError("No .md files found in data/articles/. Run scraper.py first.")

    upload_markdown_files(client, vector_store_id, article_files)
