"""Refresh the offline article snapshot.

    python scripts/capture_fixtures.py

Runs the live search and read tools over a handful of queries and writes what
they found to newsletter_agent/fixtures/articles.json. Offline mode replays
that file, so the pipeline can be demonstrated on a machine with no network.

The snapshot is a frozen moment. Re-run this when you want fresh articles.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from newsletter_agent import tools  # noqa: E402

QUERIES = [
    "latest AI agent news",
    "AI agent framework release",
    "AI agent enterprise adoption",
    "AI agent safety evaluation",
]
LIMIT_PER_QUERY = 5
MAX_ARTICLES = 14


def main() -> int:
    seen: set[str] = set()
    captured: list[dict] = []

    for query in QUERIES:
        print(f"searching: {query}")
        for hit in tools.search_news(query, limit=LIMIT_PER_QUERY, lookback_days=14):
            if hit["url"] in seen or len(captured) >= MAX_ARTICLES:
                continue
            seen.add(hit["url"])
            try:
                page = tools.fetch_article(hit["url"])
                text = page["text"] if page["ok"] else ""
            except tools.ToolError as exc:
                print(f"  skip {hit['url']}: {exc}")
                text = ""
            captured.append({**hit, "text": text or hit.get("snippet", "")})
            print(f"  + {hit['title'][:70]} ({len(text)} chars)")

    captured.sort(key=lambda item: item.get("published", ""), reverse=True)
    out = tools.FIXTURES_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(captured, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {len(captured)} articles to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
