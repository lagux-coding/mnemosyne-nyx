from __future__ import annotations

from scraper import build_slug, html_to_clean_markdown


def test_html_to_clean_markdown_preserves_structure_and_strips_noise() -> None:
    raw_html = """
    <nav><a href="/home">Nav</a></nav>
    <script>alert("x")</script>
    <a name="anchor"></a>
    <h2>Setup Guide</h2>
    <p>Read <a href="/hc/en-us/articles/123">this guide</a>.</p>
    <pre><code>echo hello</code></pre>
    <footer>Copyright</footer>
    """
    md = html_to_clean_markdown(raw_html)

    assert "## Setup Guide" in md
    assert "[this guide](/hc/en-us/articles/123)" in md
    assert "echo hello" in md
    assert "```" in md
    assert "Nav" not in md
    assert "Copyright" not in md
    assert "alert" not in md


def test_build_slug_truncates_long_titles_and_keeps_id() -> None:
    long_url = "https://support.optisigns.com/hc/en-us/articles/999-" + ("very-long-title-" * 10)
    slug = build_slug(long_url, "Fallback", 999)

    assert slug.startswith("999-")
    assert len(slug) <= 85
