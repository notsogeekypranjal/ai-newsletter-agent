"""Every prompt the Gemini provider sends, in one file so they can be read and
changed without touching the pipeline. Each one asks for JSON with an explicit
shape, which is what keeps the parsing predictable."""

from __future__ import annotations

import json
from typing import Any

from .config import MAX_ITEMS, MIN_ITEMS

PLAN_SYSTEM = (
    "You are the research planner for the weekly newsletter the goal describes. "
    "You plan before you search, and you keep plans short and concrete."
)

WRITE_SYSTEM = (
    "You are the writer of the weekly newsletter the goal describes, writing "
    "for the reader that goal names. You are concrete, calm and specific. "
    "You never invent facts, numbers or quotes that are not in the source "
    "material you were given."
)

CRITIQUE_SYSTEM = (
    "You are a demanding but fair editor reviewing a newsletter before it goes "
    "out. You look for missing context, vague claims, repetition, weak "
    "summaries and anything a reader would call filler."
)

REVISE_SYSTEM = (
    "You are the writer revising your own draft after an editor's notes. You "
    "make the smallest change that fixes each note and you keep every fact "
    "that was already correct."
)


def plan_prompt(goal: str, *, today: str, lookback_days: int) -> str:
    return f"""Goal: {goal}

Today is {today}. Search results will cover roughly the last {lookback_days} days.

Plan the research for this issue. Return JSON with exactly these keys:

{{
  "queries": ["3 to 4 short web search queries, each 2 to 6 words"],
  "audience": "one sentence describing who reads this",
  "tone": "two or three words",
  "sections": ["2 or 3 short section names for the issue"],
  "notes": "one or two sentences of guidance for the writer"
}}

The queries should overlap enough to find the same big stories from more than
one angle, and be specific enough to avoid generic AI news. Do not use quotes
or search operators."""


def write_prompt(
    goal: str,
    plan: dict[str, Any],
    articles: list[dict[str, Any]],
    *,
    today: str,
    pool_size: int | None = None,
) -> str:
    source_block = _article_block(articles)
    available = pool_size if pool_size is not None else len(articles)
    if available >= MIN_ITEMS:
        count_rule = (
            f"- Choose {MIN_ITEMS} to {MAX_ITEMS} items. Prefer range over repetition: "
            "no two items about the same event."
        )
    else:
        count_rule = (
            f"- Only {available} stories survived research, so use all of them. "
            "Do not invent an item to reach five."
        )
    return f"""Goal: {goal}
Today is {today}.

Plan you wrote earlier:
{json.dumps(plan, indent=2, ensure_ascii=False)}

Candidate articles, already read and summarised:
{source_block}

Write this week's issue. Return JSON with exactly these keys:

{{
  "subject": "under 72 characters, specific, no clickbait",
  "preheader": "one sentence that adds to the subject rather than repeating it",
  "intro": "2 to 3 sentences setting up the issue and naming the theme you see across the stories",
  "items": [
    {{
      "title": "the article headline, lightly edited for clarity if needed",
      "url": "the exact URL from the source list",
      "source": "the publisher from the source list",
      "summary": "2 to 3 sentences on what actually happened",
      "why_it_matters": "1 sentence on why this matters to the reader the goal names"
    }}
  ],
  "closing": "1 to 2 sentences signing off, no call to action"
}}

Rules:
{count_rule}
- Use only facts present in the summaries above. If a summary is thin, keep the claim thin.
- Do not invent numbers, quotes, dates or product names.
- URLs must be copied exactly from the source list.
- Order items by how much they matter, not by date."""


def fill_items_prompt(goal: str, articles: list[dict[str, Any]]) -> str:
    """One call for the stories the writer left out, so the count never depends
    on the model volunteering an item."""
    return f"""Goal: {goal}

The writer left these stories out of the issue, and the brief needs them in.
Write the two lines for each one, using only what the summary says:

{_article_block(articles)}

Return JSON with exactly this key:

{{
  "items": [
    {{
      "title": "the article headline, lightly edited for clarity if needed",
      "url": "the exact URL from the list",
      "source": "the publisher from the list",
      "summary": "2 to 3 sentences on what actually happened",
      "why_it_matters": "1 sentence on why this matters to the reader the goal names"
    }}
  ]
}}

Do not invent numbers, quotes, dates or product names. Copy the URLs exactly."""


def critique_prompt(
    goal: str, draft: dict[str, Any], *, pool_size: int, min_score: int
) -> str:
    if pool_size >= MIN_ITEMS:
        count_check = (
            f"1. Item count is between {MIN_ITEMS} and {MAX_ITEMS}. Research found "
            f"{pool_size} usable stories, so the range is reachable."
        )
    else:
        count_check = (
            f"1. Item count matches what research found. Only {pool_size} stories "
            f"survived, so an issue of {pool_size} items is correct and a full "
            f"{MIN_ITEMS} to {MAX_ITEMS} is not required this week."
        )
    return f"""Goal: {goal}

Here is the draft newsletter:

{json.dumps(draft, indent=2, ensure_ascii=False)}

Review it as an editor. Check, in this order:
{count_check}
2. Every item has a real URL, a summary of 2 to 3 sentences and a "why it matters" line.
3. No two items cover the same story.
4. The subject is under 72 characters and does not overpromise.
5. The intro says something the items do not already say.
6. No filler, no hype words, no claim that the sources do not support.

Return JSON with exactly these keys:

{{
  "score": "integer 1 to 10",
  "verdict": "ready or revise",
  "strengths": ["1 to 3 short points"],
  "issues": ["each concrete problem, empty list if none"],
  "suggestions": ["one fix per issue, same order"]
}}

Score {min_score} or above with no issues means "ready". Use "revise" if anything
in issues would embarrass the sender."""


def revise_prompt(
    goal: str, draft: dict[str, Any], critique: dict[str, Any], notes: str = ""
) -> str:
    human_note = f"\nThe editor also added this note by hand: {notes}\n" if notes.strip() else ""
    return f"""Goal: {goal}

Draft:
{json.dumps(draft, indent=2, ensure_ascii=False)}

Editor's critique:
{json.dumps(critique, indent=2, ensure_ascii=False)}
{human_note}
Rewrite the draft so every issue is fixed and every suggestion is applied.
Keep everything that was already working, and keep every item that is not the
subject of an issue: fixing a weak item means rewriting it, not deleting it.
Do not add facts that are not already in the draft.

Return JSON with exactly the same keys as the draft: subject, preheader,
intro, items (each with title, url, source, summary, why_it_matters) and
closing."""


def _article_block(articles: list[dict[str, Any]]) -> str:
    lines = []
    for index, article in enumerate(articles, start=1):
        lines.append(
            f"[{index}] title: {article.get('title', '')}\n"
            f"    url: {article.get('url', '')}\n"
            f"    source: {article.get('source', '')}\n"
            f"    published: {article.get('published', 'unknown')}\n"
            f"    summary: {article.get('summary') or article.get('snippet', '')}"
        )
    return "\n".join(lines)
