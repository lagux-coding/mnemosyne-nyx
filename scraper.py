from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as html_to_md

BASE_URL = "https://support.optisigns.com/api/v2/help_center/en-us/articles.json"
DEFAULT_OUTPUT_DIR = Path("data/articles")
REQUEST_TIMEOUT = 20
USER_AGENT = "mnemosyne-nyx/1.0 (Zendesk Help Center Sync)"

logger = logging.getLogger(__name__)


@dataclass
class ScrapedArticle:
    """Normalized Help Center article ready for storage and vector upload."""

    article_id: int
    title: str
    slug: str
    filename: str
    html_url: str
    updated_at: str
    markdown: str


def build_slug(html_url: str, title: str, article_id: int) -> str:
    """Build a short, filesystem-safe slug prefixed with the article ID."""
    path_tail = urlparse(html_url).path.rstrip("/").split("/")[-1]
    raw_slug = path_tail.removeprefix(f"{article_id}-") if path_tail else title
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw_slug.lower()).strip("-")
    short_slug = cleaned[:80].strip("-") or "article"
    return f"{article_id}-{short_slug}"


def html_to_clean_markdown(html: str) -> str:
    """Strip non-content tags from HTML and convert to clean Markdown."""
    if not html:
        return ""

    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content elements if present while keeping headings, links, and code blocks.
    for tag in soup(["script", "style", "nav", "footer", "aside", "noscript"]):
        tag.decompose()

    # Drop empty anchor placeholders such as <a name="Section"></a>.
    for anchor in soup.find_all("a"):
        if not anchor.get("href") and not anchor.get_text(strip=True):
            anchor.decompose()

    markdown = html_to_md(
        str(soup),
        heading_style="ATX",
        bullets="-",
        strip=["span"],
    )
    return re.sub(r"\n{3,}", "\n\n", markdown).strip()


def format_article_markdown(title: str, html_url: str, updated_at: str, body_html: str) -> str:
    """Wrap converted Markdown with article title and source URL for citation."""
    body_md = html_to_clean_markdown(body_html)
    lines = [
        f"# {title.strip()}",
        "",
        f"Article URL: {html_url}",
        f"Last Updated: {updated_at}",
        "",
        "---",
        "",
        body_md,
        "",
    ]
    return "\n".join(lines)


def fetch_articles(max_articles: Optional[int] = None, per_page: int = 100) -> list[ScrapedArticle]:
    """Fetch published articles from Zendesk Help Center API."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    url: Optional[str] = f"{BASE_URL}?per_page={min(per_page, 100)}"
    articles: list[ScrapedArticle] = []

    while url:
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        payload = response.json()

        for item in payload.get("articles", []):
            if item.get("draft"):
                continue

            article_id = int(item["id"])
            title = item.get("title") or f"Article {article_id}"
            html_url = item.get("html_url", "")
            updated_at = item.get("updated_at", "")
            body_html = item.get("body") or ""

            slug = build_slug(html_url, title, article_id)
            filename = f"{slug}.md"
            markdown = format_article_markdown(title, html_url, updated_at, body_html)

            articles.append(
                ScrapedArticle(
                    article_id=article_id,
                    title=title,
                    slug=slug,
                    filename=filename,
                    html_url=html_url,
                    updated_at=updated_at,
                    markdown=markdown,
                )
            )

            if max_articles and len(articles) >= max_articles:
                return articles

        url = payload.get("next_page")

    return articles


def save_articles(articles: list[ScrapedArticle], output_dir: Path = DEFAULT_OUTPUT_DIR) -> list[Path]:
    """Write scraped Markdown articles to disk and return saved file paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for article in articles:
        file_path = output_dir / article.filename
        file_path.write_text(article.markdown, encoding="utf-8")
        saved_paths.append(file_path)

    return saved_paths


def run_scrape(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    max_articles: Optional[int] = None,
) -> list[ScrapedArticle]:
    """Fetch articles and persist them as Markdown files."""
    logger.info("Fetching articles from %s (limit=%s)...", BASE_URL, max_articles or "all")
    articles = fetch_articles(max_articles=max_articles)
    saved = save_articles(articles, output_dir=output_dir)
    logger.info("Saved %d Markdown files to %s", len(saved), output_dir)
    return articles


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    limit_env = os.getenv("MAX_ARTICLES")
    limit = int(limit_env) if limit_env and int(limit_env) > 0 else None
    run_scrape(max_articles=limit)
