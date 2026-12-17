from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from scraper import DEFAULT_OUTPUT_DIR, ScrapedArticle, run_scrape
from vector_store import get_client, remove_markdown_file, upload_markdown_files

DEFAULT_STATE_PATH = Path("data/state.json")
DEFAULT_LOG_PATH = Path("logs/daily_job.log")
DEFAULT_VECTOR_STORE_NAME = "optibot-kb"

logger = logging.getLogger(__name__)


def setup_logging(log_path: Path = DEFAULT_LOG_PATH) -> None:
    """Log job progress and results to both console and logs/daily_job.log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    # Silence verbose per-request HTTP logs from OpenAI's underlying HTTP client.
    for noisy_logger in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def compute_hash(text: str) -> str:
    """Return SHA-256 hex digest for article Markdown content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_state(state_path: Path = DEFAULT_STATE_PATH) -> dict:
    """Load previous sync state from JSON file if it exists."""
    if not state_path.exists():
        return {"vector_store_id": None, "articles": {}}
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_state(state: dict, state_path: Path = DEFAULT_STATE_PATH) -> None:
    """Persist sync state to JSON file."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def resolve_vector_store_id(client, saved_vs_id: str | None = None) -> str:
    """Use VECTOR_STORE_ID from env, saved state, or find/create a default Vector Store."""
    env_vs_id = os.getenv("VECTOR_STORE_ID")
    if env_vs_id:
        return env_vs_id

    if saved_vs_id:
        return saved_vs_id

    for vs in client.vector_stores.list(limit=20):
        if vs.name == DEFAULT_VECTOR_STORE_NAME:
            logger.info("Reusing existing Vector Store: %s (%s)", vs.name, vs.id)
            return vs.id

    created = client.vector_stores.create(name=DEFAULT_VECTOR_STORE_NAME)
    logger.info("Created new Vector Store: %s (%s)", created.name, created.id)
    return created.id


def sync_articles(
    articles: list[ScrapedArticle],
    client,
    vector_store_id: str,
    state_path: Path = DEFAULT_STATE_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, int]:
    """Detect added/updated/skipped articles by content hash and upload only the delta."""
    state = load_state(state_path)
    if state.get("vector_store_id") == vector_store_id:
        articles_state: dict[str, dict[str, str]] = state.get("articles", {})
    else:
        articles_state = {}

    to_upload: list[tuple[ScrapedArticle, str, str]] = []
    skipped_count = 0

    for article in articles:
        key = str(article.article_id)
        content_hash = compute_hash(article.markdown)
        prev = articles_state.get(key)

        if prev is None:
            to_upload.append((article, content_hash, "added"))
        elif prev.get("hash") != content_hash:
            old_file_id = prev.get("file_id")
            if old_file_id:
                remove_markdown_file(client, vector_store_id, old_file_id)
            to_upload.append((article, content_hash, "updated"))
        else:
            skipped_count += 1

    added_count = 0
    updated_count = 0
    estimated_chunks = 0

    if to_upload:
        delta_paths = [output_dir / article.filename for article, _, _ in to_upload]
        uploaded_map, estimated_chunks = upload_markdown_files(client, vector_store_id, delta_paths)

        for article, content_hash, change_type in to_upload:
            articles_state[str(article.article_id)] = {
                "filename": article.filename,
                "hash": content_hash,
                "file_id": uploaded_map[article.filename],
                "updated_at": article.updated_at,
            }
            if change_type == "added":
                added_count += 1
            else:
                updated_count += 1

    save_state(
        {"vector_store_id": vector_store_id, "articles": articles_state},
        state_path=state_path,
    )

    counts = {
        "added": added_count,
        "updated": updated_count,
        "skipped": skipped_count,
        "estimated_chunks": estimated_chunks,
    }
    logger.info(
        "Sync summary | added=%d updated=%d skipped=%d | estimated_chunks=%d",
        counts["added"],
        counts["updated"],
        counts["skipped"],
        counts["estimated_chunks"],
    )
    return counts


def main() -> int:
    setup_logging(DEFAULT_LOG_PATH)
    load_dotenv()
    logger.info("=== Starting daily sync job ===")

    try:
        limit_env = os.getenv("MAX_ARTICLES")
        max_articles = int(limit_env) if limit_env and int(limit_env) > 0 else None

        articles = run_scrape(output_dir=DEFAULT_OUTPUT_DIR, max_articles=max_articles)

        client = get_client()
        state = load_state(DEFAULT_STATE_PATH)
        vector_store_id = resolve_vector_store_id(client, saved_vs_id=state.get("vector_store_id"))

        sync_articles(
            articles=articles,
            client=client,
            vector_store_id=vector_store_id,
            state_path=DEFAULT_STATE_PATH,
            output_dir=DEFAULT_OUTPUT_DIR,
        )
        logger.info("=== Sync job succeeded ===")
        return 0
    except Exception as exc:
        logger.exception("=== Sync job failed: %s ===", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
