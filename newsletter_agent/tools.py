"""The four tools the agent uses.

    search_news        recent articles for a query, from Bing News and Hacker News
    fetch_article      download one page and pull the readable text out
    summarize_text     shorten long text without calling a model
    render_newsletter  turn the finished draft into Markdown and HTML

The graph calls them as plain functions rather than handing them to the model as
function-calling schemas: the pipeline is fixed, so the model never has to pick
a tool, and every call shows up in the trace where it can be checked.

Network failures raise ToolError. The graph catches those and skips the source
or falls back to the search snippet, so one dead link cannot end a run.
"""

from __future__ import annotations

import html
import json
import logging
import re
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests

log = logging.getLogger(__name__)

FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "articles.json"
USER_AGENT = "newsletter-agent/1.0 (take-home project)"
REQUEST_TIMEOUT = 20
MIN_ARTICLE_CHARS = 400


class ToolError(RuntimeError):
    """A tool could not do its job."""


def search_news(
    query: str,
    *,
    limit: int = 8,
    lookback_days: int = 10,
    offline: bool = False,
) -> list[dict[str, Any]]:
    """Return recent articles about `query`, newest first.

    Two free sources are merged: Bing News RSS (broad coverage, publisher
    snippets) and the Hacker News search API (technical stories, direct links).
    Results are deduplicated by URL and title, filtered by date, then sorted.
    """
    if offline:
        return _search_fixtures(query, limit=limit)

    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    collected: list[dict[str, Any]] = []
    errors: list[str] = []

    for name, searcher in (("bing", _search_bing_news), ("hackernews", _search_hacker_news)):
        try:
            collected.extend(searcher(query, limit=limit))
        except Exception as exc:  # one source failing is not fatal
            log.warning("search source %s failed for %r: %s", name, query, exc)
            errors.append(f"{name}: {exc}")

    if not collected and errors:
        raise ToolError("every search source failed for %r (%s)" % (query, "; ".join(errors)))

    fresh = [hit for hit in collected if _is_recent(hit.get("published", ""), cutoff)]
    deduped = _dedupe(fresh)
    deduped.sort(key=lambda hit: hit.get("published", ""), reverse=True)
    return deduped[:limit]


def _search_bing_news(query: str, limit: int) -> list[dict[str, Any]]:
    url = "https://www.bing.com/news/search"
    response = requests.get(
        url,
        params={"q": query, "format": "RSS", "count": limit * 2},
        headers={"User-Agent": USER_AGENT},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    root = ET.fromstring(response.content)
    hits = []
    for item in root.findall("./channel/item"):
        link = _unwrap_bing_link(item.findtext("link") or "")
        if not link:
            continue
        hits.append(
            {
                "title": _clean_title(item.findtext("title") or ""),
                "url": link,
                "source": _domain(link),
                "published": _iso_date(item.findtext("pubDate") or ""),
                "snippet": _strip_html(item.findtext("description") or ""),
            }
        )
    return hits


def _search_hacker_news(query: str, limit: int) -> list[dict[str, Any]]:
    response = requests.get(
        "https://hn.algolia.com/api/v1/search_by_date",
        params={"query": query, "tags": "story", "hitsPerPage": limit * 3},
        headers={"User-Agent": USER_AGENT},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    hits = []
    for story in response.json().get("hits", []):
        link = story.get("url")
        if not link:  # "Ask HN" posts have no article behind them
            continue
        if (story.get("points") or 0) < 3:
            continue
        hits.append(
            {
                "title": (story.get("title") or "").strip(),
                "url": link,
                "source": _domain(link),
                "published": _iso_date(story.get("created_at") or ""),
                "snippet": "",
            }
        )
    return hits


def _search_fixtures(query: str, limit: int) -> list[dict[str, Any]]:
    """Offline stand-in for the two live sources.

    The snapshot in fixtures/articles.json was captured from the same two
    sources, so offline runs produce real articles, just a frozen set of them.
    Results are ranked by how many words they share with the query.
    """
    fixtures = _load_fixtures()
    words = set(_words(query))
    ranked = sorted(
        fixtures,
        key=lambda item: -len(words & set(_words(item.get("title", "") + " " + item.get("snippet", "")))),
    )
    return [dict(item) for item in ranked[:limit]]


def _load_fixtures() -> list[dict[str, Any]]:
    if not FIXTURES_PATH.exists():
        raise ToolError(f"offline snapshot missing: {FIXTURES_PATH}")
    with FIXTURES_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


# Words that place a story in this newsletter's subject: agents, the tooling
# around them, and the people building them.
AGENT_TERMS = ("agent", "agents", "agentic", "tool calling", "tool use", "mcp",
               "orchestration", "guardrail", "guardrails", "autonomous", "llm",
               "multi-agent", "eval", "evals", "context window", "function calling")

# Words that put a story in a different section of the paper, whatever else it
# mentions. A 401(k) story is not agent news because an agent appears in it.
OFF_TOPIC_TERMS = ("401(k)", "401k", "retirement", "pension", "dividend", "mortgage",
                   "marriage", "divorce", "horoscope", "recipe", "celebrity",
                   "box office", "lottery", "transfer window", "fantasy football")

# Copy written by a vendor's marketing team rather than by a reporter.
PROMO_TERMS = ("press release", "einpresswire", "pr newswire", "prnewswire",
               "globenewswire", "business wire", "is pleased to announce",
               "pleased to announce", "sponsored content", "this ad supports",
               # Announcement verbs. Reporting uses "said" and "told"; a
               # marketing team writes "announces" and "unveils".
               "announces", "announcing", "unveils", "unveiled", "sets out")


def _term_re(terms: tuple[str, ...]) -> re.Pattern[str]:
    """Match whole terms, including ones that end in punctuation like "401(k)".

    A plain word boundary fails there because ")" is not a word character, so
    the edges are guarded by hand instead.
    """
    return re.compile(
        r"(?<![a-z0-9])(" + "|".join(re.escape(term) for term in terms) + r")(?![a-z0-9])",
        re.IGNORECASE,
    )


AGENT_RE = _term_re(AGENT_TERMS)
OFF_TOPIC_RE = _term_re(OFF_TOPIC_TERMS)
PROMO_RE = _term_re(PROMO_TERMS)


def score_relevance(article: dict[str, Any]) -> tuple[int, list[str]]:
    """Score how much a story belongs in an AI-agent newsletter.

    Returns the score and the reasons for it, so a dropped story can be
    explained in the trace instead of disappearing quietly. A title mention
    counts double: the headline is the strongest signal of what a story is
    actually about.
    """
    title = article.get("title", "")
    summary = article.get("summary") or article.get("snippet") or ""
    url = article.get("url", "")

    title_hits = {match.group(0).lower() for match in AGENT_RE.finditer(title)}
    summary_hits = {match.group(0).lower() for match in AGENT_RE.finditer(summary)}
    score = 2 * len(title_hits) + len(summary_hits)

    reasons: list[str] = []
    if title_hits:
        reasons.append("about " + ", ".join(sorted(title_hits)[:2]))

    off_topic = {match.group(0).lower() for match in OFF_TOPIC_RE.finditer(title + " " + summary)}
    if off_topic:
        score -= 6
        reasons.append("off topic: " + ", ".join(sorted(off_topic)[:2]))

    promo = {match.group(0).lower() for match in PROMO_RE.finditer(title + " " + summary)}
    if "/press-release/" in url.lower():
        promo.add("press release page")
    if promo:
        score -= 5
        reasons.append("promotional: " + ", ".join(sorted(promo)[:2]))

    return score, reasons


def dedupe_stories(articles: list[dict[str, Any]], *, overlap: float = 0.55) -> list[dict[str, Any]]:
    """Drop stories that cover the same announcement.

    Two outlets rewriting the same press release are one story to a reader.
    Titles are compared on their significant words, so "Coupa announces its
    latest release with AI agents" and "Coupa's latest release moves AI agents
    from advising to acting" collapse into the first one kept.
    """
    kept: list[dict[str, Any]] = []
    for article in articles:
        words = _significant_words(article.get("title", ""))
        duplicate = False
        for existing in kept:
            other = _significant_words(existing.get("title", ""))
            if words and other and len(words & other) / len(words | other) >= overlap:
                duplicate = True
                break
        if not duplicate:
            kept.append(article)
    return kept


def _significant_words(title: str) -> set[str]:
    return {word for word in _words(title) if len(word) > 3 and word not in STOPWORDS}


def fetch_article(url: str, *, max_chars: int = 6000, offline: bool = False) -> dict[str, Any]:
    """Download one article and return `{"url", "text", "ok"}`.

    `ok` is False when the page loaded but had too little text to summarise
    (paywalls, cookie walls, JavaScript-only sites). The caller falls back to
    the search snippet in that case.
    """
    if offline:
        for item in _load_fixtures():
            if item.get("url") == url:
                text = (item.get("text") or "")[:max_chars]
                return {"url": url, "text": text, "ok": len(text) >= MIN_ARTICLE_CHARS}
        return {"url": url, "text": "", "ok": False}

    try:
        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ToolError(f"could not fetch {url}: {exc}") from exc

    text = _html_to_text(response.text)[:max_chars]
    return {"url": url, "text": text, "ok": len(text) >= MIN_ARTICLE_CHARS}


STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be",
    "been", "but", "by", "can", "could", "did", "do", "does", "for", "from", "had",
    "has", "have", "he", "her", "here", "him", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "just", "like", "more", "most", "my", "new", "no", "not", "now",
    "of", "on", "one", "only", "or", "other", "our", "out", "over", "said", "says",
    "she", "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "two", "up", "us", "use", "was",
    "we", "were", "what", "when", "which", "who", "will", "with", "would", "you",
    "your",
}


def summarize_text(text: str, *, max_sentences: int = 3) -> str:
    """Pick the most representative sentences from `text`.

    A simple frequency method: score each sentence by the words it contains
    (ignoring stopwords), keep the top few, then restore the original order so
    the summary still reads like prose. No model call, so it is free and
    repeatable.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return ""
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    frequencies = Counter(
        word for word in _words(text) if word not in STOPWORDS and len(word) > 2
    )
    if not frequencies:
        return " ".join(sentences[:max_sentences])

    half = len(sentences) * 0.5
    scored: list[tuple[float, int]] = []
    for index, sentence in enumerate(sentences):
        words = [w for w in _words(sentence) if w not in STOPWORDS and len(w) > 2]
        if not words:
            continue
        score = sum(frequencies[word] for word in words) / len(words)
        if index < half:  # lead sentences usually carry the point
            score *= 1.15
        scored.append((score, index))

    # Start with the article's own opening sentence when it reads like prose,
    # then add the highest scoring sentences. A summary that starts mid-thought
    # is worse than a slightly less central one that starts at the beginning.
    chosen = {0} if len(sentences[0]) >= 80 else set()
    for _, index in sorted(scored, reverse=True):
        if len(chosen) >= max_sentences:
            break
        chosen.add(index)
    return _trim(" ".join(sentences[index] for index in sorted(chosen)), 520)


def _trim(text: str, limit: int) -> str:
    """Cut at the last sentence boundary under `limit` characters."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    boundary = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return cut[: boundary + 1] if boundary > 0 else cut.rstrip() + "."


def render_newsletter(draft: dict[str, Any], *, goal: str, generated_at: datetime) -> dict[str, str]:
    """Turn the draft into Markdown, HTML and a plain-text email body."""
    subject = draft.get("subject", "").strip()
    items = draft.get("items", [])
    stamp = generated_at.strftime("%d %B %Y")

    markdown_parts = [f"# {subject}", ""]
    if draft.get("preheader"):
        markdown_parts += [f"_{draft['preheader']}_", ""]
    markdown_parts += [draft.get("intro", ""), ""]

    for number, item in enumerate(items, start=1):
        meta = " · ".join(part for part in (item.get("source", ""),) if part)
        markdown_parts.append(f"## {number}. {item.get('title', '')}")
        if meta:
            markdown_parts.append(f"{meta}")
        markdown_parts.append("")
        markdown_parts.append(item.get("summary", ""))
        markdown_parts.append("")
        markdown_parts.append(f"**Why it matters:** {item.get('why_it_matters', '')}")
        markdown_parts.append("")
        markdown_parts.append(f"[Read it]({item.get('url', '')})")
        markdown_parts.append("")

    if draft.get("closing"):
        markdown_parts += [draft["closing"], ""]
    markdown_parts += ["---", f"Goal: {goal}", f"Generated {stamp}"]

    plain_lines = [subject, ""]
    if draft.get("preheader"):
        plain_lines += [draft["preheader"], ""]
    plain_lines += [draft.get("intro", ""), ""]
    for number, item in enumerate(items, start=1):
        plain_lines += [
            f"{number}. {item.get('title', '')} ({item.get('source', '')})",
            item.get("summary", ""),
            f"Why it matters: {item.get('why_it_matters', '')}",
            item.get("url", ""),
            "",
        ]
    if draft.get("closing"):
        plain_lines += [draft["closing"], ""]
    plain_lines += ["--", "Sent by the newsletter agent (simulated)."]

    return {
        "subject": subject,
        "markdown": "\n".join(markdown_parts).strip() + "\n",
        "html": _render_html(draft, goal=goal, stamp=stamp),
        "plain": "\n".join(plain_lines).strip() + "\n",
    }


def _render_html(draft: dict[str, Any], *, goal: str, stamp: str) -> str:
    def esc(value: str) -> str:
        return html.escape(value or "")

    rows = []
    for number, item in enumerate(draft.get("items", []), start=1):
        rows.append(
            f"""
      <tr><td style="padding:0 0 28px 0;">
        <div style="font-size:13px;letter-spacing:0.08em;text-transform:uppercase;color:#8a8f98;margin-bottom:6px;">
          {number:02d} &nbsp;·&nbsp; {esc(item.get('source', ''))}
        </div>
        <a href="{esc(item.get('url', ''))}" style="color:#111827;text-decoration:none;">
          <h2 style="font-size:19px;line-height:1.35;margin:0 0 10px 0;font-weight:600;">{esc(item.get('title', ''))}</h2>
        </a>
        <p style="margin:0 0 10px 0;color:#374151;font-size:15px;line-height:1.6;">{esc(item.get('summary', ''))}</p>
        <p style="margin:0 0 10px 0;color:#111827;font-size:14px;line-height:1.6;">
          <strong style="color:#4b5563;">Why it matters:</strong> {esc(item.get('why_it_matters', ''))}
        </p>
        <a href="{esc(item.get('url', ''))}" style="color:#1f6feb;font-size:14px;text-decoration:none;">Read the article &rarr;</a>
      </td></tr>"""
        )

    preheader = (
        f'<div style="display:none;max-height:0;overflow:hidden;opacity:0;">{esc(draft.get("preheader", ""))}</div>'
        if draft.get("preheader")
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(draft.get('subject', 'Newsletter'))}</title>
</head>
<body style="margin:0;padding:0;background:#f3f4f6;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
{preheader}
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f3f4f6;padding:32px 12px;">
  <tr><td align="center">
    <table role="presentation" width="640" cellpadding="0" cellspacing="0" style="max-width:640px;background:#ffffff;border-radius:10px;padding:36px 36px 20px 36px;">
      <tr><td>
        <div style="font-size:12px;letter-spacing:0.12em;text-transform:uppercase;color:#6b7280;margin-bottom:14px;">AI Agent Weekly</div>
        <h1 style="font-size:26px;line-height:1.3;margin:0 0 14px 0;color:#111827;font-weight:700;">{esc(draft.get('subject', ''))}</h1>
        <p style="margin:0 0 26px 0;color:#374151;font-size:15px;line-height:1.65;">{esc(draft.get('intro', ''))}</p>
        <hr style="border:none;border-top:1px solid #e5e7eb;margin:0 0 26px 0;">
      </td></tr>
      <tr><td><table role="presentation" width="100%" cellpadding="0" cellspacing="0">{''.join(rows)}
      </table></td></tr>
      <tr><td>
        <p style="margin:0 0 18px 0;color:#374151;font-size:15px;line-height:1.65;">{esc(draft.get('closing', ''))}</p>
        <hr style="border:none;border-top:1px solid #e5e7eb;margin:0 0 16px 0;">
        <p style="margin:0 0 4px 0;color:#9ca3af;font-size:12px;line-height:1.6;">Goal: {esc(goal)}</p>
        <p style="margin:0;color:#9ca3af;font-size:12px;line-height:1.6;">Compiled {stamp} by the newsletter agent. Sending is simulated.</p>
      </td></tr>
    </table>
  </td></tr>
</table>
</body>
</html>
"""


def _unwrap_bing_link(link: str) -> str:
    """Bing wraps publisher links in a redirect. Pull the real URL out."""
    if not link:
        return ""
    parsed = urlparse(link)
    if parsed.netloc.endswith("bing.com"):
        target = parse_qs(parsed.query).get("url")
        return target[0] if target else ""
    return link if parsed.scheme in {"http", "https"} else ""


def _clean_title(title: str) -> str:
    """Bing appends " - Publisher" to titles. Drop it."""
    cleaned = re.sub(r"\s+", " ", title).strip()
    if " - " in cleaned:
        head, tail = cleaned.rsplit(" - ", 1)
        if 0 < len(tail) <= 40:
            return head.strip()
    return cleaned


def _domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _iso_date(value: str) -> str:
    """Normalise RSS and ISO timestamps to YYYY-MM-DD. Unknown dates sort last."""
    if not value:
        return ""
    try:
        if value.endswith("GMT") or "," in value:
            return parsedate_to_datetime(value).date().isoformat()
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
    except (TypeError, ValueError):
        return ""


def _is_recent(published: str, cutoff: datetime) -> bool:
    if not published:
        return True  # undated items are allowed through, they just sort last
    try:
        return datetime.fromisoformat(published).replace(tzinfo=timezone.utc) >= cutoff
    except ValueError:
        return True


def _dedupe(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique = []
    for hit in hits:
        url_key = _normalise_url(hit.get("url", ""))
        title_key = re.sub(r"[^a-z0-9]+", "", hit.get("title", "").lower())[:80]
        if not url_key or url_key in seen_urls or title_key in seen_titles:
            continue
        seen_urls.add(url_key)
        seen_titles.add(title_key)
        unique.append(hit)
    return unique


def _normalise_url(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    return f"{host}{parsed.path}".rstrip("/")


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(text))).strip()


class _TextExtractor(HTMLParser):
    """Pulls prose out of a page.

    Text inside <p> tags is collected as paragraphs. Text anywhere else is kept
    as loose lines, which is the fallback for sites that do not use paragraphs.
    Navigation, scripts, forms and asides are skipped entirely: on most news
    pages that junk is longer than the article.
    """

    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "header",
            "form", "iframe", "aside", "figure", "button"}
    BREAK = {"div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article"}
    MIN_LENGTH = 60

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.paragraphs: list[str] = []
        self.lines: list[str] = []
        self._paragraph: list[str] = []
        self._line: list[str] = []
        self._in_paragraph = 0
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag == "p":
            self._end_paragraph()
            self._in_paragraph += 1
        elif tag in self.BREAK:
            if self._in_paragraph:
                self._paragraph.append(" ")
            else:
                self._end_line()

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            if self._skip_depth:
                self._skip_depth -= 1
        elif tag == "p":
            self._end_paragraph()
            self._in_paragraph = max(0, self._in_paragraph - 1)
        elif tag in self.BREAK and not self._in_paragraph:
            self._end_line()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_paragraph:
            self._paragraph.append(data)
        else:
            self._line.append(data)

    def flush(self) -> None:
        self._end_paragraph()
        self._end_line()

    def _end_paragraph(self) -> None:
        text = _squash("".join(self._paragraph))
        self._paragraph = []
        if len(text) >= self.MIN_LENGTH:
            self.paragraphs.append(text)

    def _end_line(self) -> None:
        text = _squash("".join(self._line))
        self._line = []
        if len(text) >= self.MIN_LENGTH:
            self.lines.append(text)


def _html_to_text(page: str) -> str:
    """Return the prose of an HTML page, one block per line."""
    extractor = _TextExtractor()
    extractor.feed(page)
    extractor.flush()
    blocks = extractor.paragraphs if len(extractor.paragraphs) >= 3 else extractor.lines
    return "\n".join(_dedupe_lines(blocks))


def _dedupe_lines(blocks: list[str]) -> list[str]:
    kept: list[str] = []
    for block in blocks:
        if kept and block == kept[-1]:
            continue
        kept.append(block)
    return kept


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# A sentence in a summary has to read like prose: it needs a verb, it cannot be
# a list of names, and its quotes have to close. Without these rules a scraper's
# captions and pull quotes end up in the newsletter.
VERB = re.compile(
    r"\b(is|are|was|were|has|have|had|will|would|can|could|may|might|must|should|"
    r"said|says|told|announced|launched|released|built|build|makes|made|uses|used|"
    r"added|adds|shows|showed|found|finds|plans|wants|needs|works|working|moves|"
    r"moved|ships|shipped|writes|wrote|reports|reported|explains|explained|argues|"
    r"warns|expects|estimates|introduces|expands|raises|grew|grows|faces|facing|"
    r"calls|keeps|comes|goes|takes|gives|puts|runs|sells|buys|offers|requires|"
    r"means|marks|becomes|remains|includes|became|began|starts|started)\b",
    re.IGNORECASE,
)

# Lines that appear on the page but are not the article. Keeping them out of
# summaries is the difference between "reads like a summary" and "reads like a
# scrape".
BOILERPLATE = re.compile(
    r"(may contain links from our sponsors|affiliate links|subscribe to our|sign up for our|"
    r"all rights reserved|originally published|follow us on|share this article|"
    r"cookie (settings|policy)|advertisement|this ad supports)",
    re.IGNORECASE,
)


def _split_sentences(text: str) -> list[str]:
    """Split into finished sentences. Fragments and headline stubs are dropped."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", cleaned)
    sentences = []
    for part in parts:
        candidate = part.strip()
        if len(candidate) < 40 or len(candidate.split()) < 8:
            continue
        if not re.search(r"[.!?][\"'\u201d\u2019)]?$", candidate):
            continue
        if candidate[0].islower() or candidate[0].isdigit():
            continue  # a fragment left over from a paragraph break
        if BOILERPLATE.search(candidate):
            continue
        if candidate.count('"') % 2:
            continue  # an unclosed quote, usually a pull quote cut in half
        if not VERB.search(candidate):
            continue  # a caption or a list of names, not a sentence
        if _mostly_names(candidate):
            continue
        sentences.append(candidate)
    return sentences


def _mostly_names(sentence: str) -> bool:
    """True for things like "Alan Flower, EVP and Head of AI Labs at HCLTech.".

    Those are captions and bylines. They pass a verb check now and then and they
    read badly at the start of a summary.
    """
    words = sentence.split()
    if len(words) < 6:
        return True
    capitalised = sum(1 for word in words if word[:1].isupper())
    return capitalised / len(words) > 0.55


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower())
