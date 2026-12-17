from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from scraper import DEFAULT_OUTPUT_DIR, run_scrape
from vector_store import get_client, upload_markdown_files

DEFAULT_VECTOR_STORE_NAME = "optibot-kb"

logger = logging.getLogger(__name__)


def resolve_vector_store_id(client) -> str:
    """Use VECTOR_STORE_ID from env, or find/create a default Vector Store."""
    env_vs_id = os.getenv("VECTOR_STORE_ID")
    if env_vs_id:
        return env_vs_id

    for vs in client.vector_stores.list(limit=20):
        if vs.name == DEFAULT_VECTOR_STORE_NAME:
            logger.info("Reusing existing Vector Store: %s (%s)", vs.name, vs.id)
            return vs.id

    created = client.vector_stores.create(name=DEFAULT_VECTOR_STORE_NAME)
    logger.info("Created new Vector Store: %s (%s)", created.name, created.id)
    return created.id


def main() -> int:
    load_dotenv()

    limit_env = os.getenv("MAX_ARTICLES")
    max_articles = int(limit_env) if limit_env and int(limit_env) > 0 else None

    articles = run_scrape(output_dir=DEFAULT_OUTPUT_DIR, max_articles=max_articles)
    file_paths = [DEFAULT_OUTPUT_DIR / article.filename for article in articles]

    client = get_client()
    vector_store_id = resolve_vector_store_id(client)
    upload_markdown_files(client, vector_store_id, file_paths)

    logger.info("Pipeline completed for %d articles.", len(file_paths))
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    raise SystemExit(main())
