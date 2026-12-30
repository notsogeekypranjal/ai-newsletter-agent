"""The model layer.

The graph needs four decisions from a model: plan the research, write the draft,
critique the draft, revise the draft. Both implementations answer the same four
methods, so the pipeline does not care which one is running.

MockLLM is not a stub that skips work. It runs the same four steps over the
articles research actually found, using rules instead of a model, which is what
lets the whole pipeline run with no key and lets the tests be deterministic.
Its writer deliberately keeps up to eight items so the critique has a real
problem to catch and the revision loop has something to fix.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import date
from typing import Any

from . import prompts
from .config import MAX_ITEMS, MIN_ITEMS
from .state import Critique, Draft, Plan

log = logging.getLogger(__name__)

try:  # mock mode works without the SDK installed
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - only hit when the SDK is missing
    genai = None
    genai_types = None


class LLMError(RuntimeError):
    """The model could not produce something usable."""


class LLM:
    """The four decisions the pipeline asks a model for."""

    name = "base"

    def plan_research(self, goal: str, *, today: str) -> Plan:
        raise NotImplementedError

    def write_newsletter(
        self, goal: str, plan: Plan, articles: list[dict[str, Any]], *, pool_size: int | None = None
    ) -> Draft:
        raise NotImplementedError

    def critique_newsletter(
        self, goal: str, draft: Draft, *, min_score: int, pool_size: int
    ) -> Critique:
        raise NotImplementedError

    def revise_newsletter(
        self, goal: str, draft: Draft, critique: Critique, *, notes: str = ""
    ) -> Draft:
        raise NotImplementedError

    def fill_items(self, goal: str, articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Write the items for stories the draft left out."""
        raise NotImplementedError


class GeminiLLM(LLM):
    """Real model calls, JSON in and JSON out."""

    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        if genai is None:
            raise LLMError(
                "google-genai is not installed. Run `pip install -r requirements.txt`, "
                "or use mock mode."
            )
        self.model = model
        self._client = genai.Client(api_key=api_key)

    def plan_research(self, goal: str, *, today: str) -> Plan:
        raw = self._json(
            prompts.plan_prompt(goal, today=today, lookback_days=10),
            system=prompts.PLAN_SYSTEM,
        )
        queries = [str(q).strip() for q in _as_list(raw.get("queries")) if str(q).strip()]
        if not queries:
            raise LLMError("the planner returned no search queries")
        return Plan(
            queries=queries[:4],
            audience=_as_text(raw.get("audience")),
            tone=_as_text(raw.get("tone")),
            sections=[_as_text(s) for s in _as_list(raw.get("sections"))],
            notes=_as_text(raw.get("notes")),
        )

    def write_newsletter(
        self, goal: str, plan: Plan, articles: list[dict[str, Any]], *, pool_size: int | None = None
    ) -> Draft:
        raw = self._json(
            prompts.write_prompt(
                goal, plan, articles, today=_today_label(), pool_size=pool_size
            ),
            system=prompts.WRITE_SYSTEM,
        )
        draft = _clean_draft(raw)
        if not draft["items"]:
            raise LLMError("the writer returned no usable items")
        return draft

    def critique_newsletter(
        self, goal: str, draft: Draft, *, min_score: int, pool_size: int
    ) -> Critique:
        raw = self._json(
            prompts.critique_prompt(
                goal, draft, pool_size=pool_size, min_score=min_score
            ),
            system=prompts.CRITIQUE_SYSTEM,
        )
        return _clean_critique(raw, min_score=min_score)

    def revise_newsletter(
        self, goal: str, draft: Draft, critique: Critique, *, notes: str = ""
    ) -> Draft:
        raw = self._json(
            prompts.revise_prompt(goal, draft, critique, notes), system=prompts.REVISE_SYSTEM
        )
        revised = _clean_draft(raw)
        if not revised["items"]:
            raise LLMError("the revision came back empty")
        return revised

    def fill_items(self, goal: str, articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
        raw = self._json(
            prompts.fill_items_prompt(goal, articles), system=prompts.WRITE_SYSTEM
        )
        return _clean_draft(raw)["items"]

    def _json(self, prompt: str, *, system: str) -> dict[str, Any]:
        """Ask for JSON. Retries the call on a transient error and the parse once."""
        parse_error: Exception | None = None

        for attempt in range(3):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=system,
                        response_mime_type="application/json",
                        temperature=0.4,
                    ),
                )
            except Exception as exc:  # network, quota, bad key
                if _is_transient(exc) and attempt < 2:
                    log.warning("Gemini was busy (%s), retrying", exc)
                    time.sleep(2 * (attempt + 1))
                    continue
                raise LLMError(f"Gemini request failed: {exc}") from exc

            text = getattr(response, "text", "") or ""
            try:
                return _loads_json(text)
            except ValueError as exc:
                parse_error = exc
                log.warning("Gemini returned unparsable JSON on attempt %s", attempt + 1)
                prompt = prompt + "\n\nReturn only the JSON object. No prose, no code fences."

        raise LLMError(f"Gemini did not return usable JSON: {parse_error}")


def _is_transient(exc: Exception) -> bool:
    """True for the errors worth retrying: the model was busy, not wrong."""
    message = str(exc).upper()
    return any(
        marker in message
        for marker in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED")
    )


# One sentence per item, rotated so the eight items do not read identically.
FRAMINGS = [
    "Sets expectations for what an agent can do unaided this quarter.",
    "Useful for teams deciding where an agent belongs in a real workflow.",
    "Another data point on how much supervision agents still need.",
    "Worth reading before you quote an agent's output to a customer.",
    "A reminder that the boring parts of agent work are still the hard parts.",
    "Signals which part of the stack is getting commoditised next.",
    "Good counterweight to the demo-driven coverage of the last few months.",
    "Matters if you are choosing between building an agent and buying one.",
]

MOCK_ITEM_LIMIT = 8  # more than the brief allows, on purpose: the critique fixes it
SUBJECT_LIMIT = 72


class MockLLM(LLM):
    """Deterministic stand-in for Gemini.

    Queries built from the goal, summaries taken from the research step, and a
    critique that runs real checks over the draft.
    """

    name = "mock"

    def plan_research(self, goal: str, *, today: str) -> Plan:
        topic = _topic(goal)
        return Plan(
            queries=[
                topic,
                "AI agent framework release",
                "AI agent enterprise adoption",
                "AI agent safety evaluation",
            ],
            audience="engineers and product people who build with LLM agents",
            tone="plain, specific, no hype",
            sections=["This week", "Worth a closer look"],
            notes=f"Mock planner. Topic read from the goal: {topic}.",
        )

    def write_newsletter(
        self, goal: str, plan: Plan, articles: list[dict[str, Any]], *, pool_size: int | None = None
    ) -> Draft:
        topic = _topic(goal)
        candidates = [a for a in articles if a.get("title") and a.get("url")]
        # Readable stories first, then newest first: a story we could actually
        # read supports a better summary than one we only have a headline for.
        candidates.sort(
            key=lambda a: (bool(a.get("readable")), a.get("relevance", 0), a.get("published", "")),
            reverse=True,
        )
        usable = candidates[:MOCK_ITEM_LIMIT]
        if not usable:
            raise LLMError("no articles to write about")

        items = []
        for index, article in enumerate(usable):
            items.append(
                {
                    "title": article["title"],
                    "url": article["url"],
                    "source": article.get("source", ""),
                    "summary": _strip_headline(
                        (article.get("summary") or article.get("snippet") or "").strip(),
                        article["title"],
                    ),
                    "why_it_matters": FRAMINGS[index % len(FRAMINGS)],
                }
            )

        return Draft(
            subject=f"{topic[:1].upper()}{topic[1:]}: {len(items)} stories this week",
            preheader="What shipped, what broke, and what it means if you run agents in production.",
            intro=(
                f"This issue tracks {topic}: what shipped, what broke, and what the people "
                f"building on top of it are arguing about. The {len(items)} stories below are "
                "ordered by how much they change the day-to-day of running agents."
            ),
            items=items,
            closing="That is the issue for this week. The next one lands in seven days.",
        )

    def critique_newsletter(
        self, goal: str, draft: Draft, *, min_score: int, pool_size: int
    ) -> Critique:
        """Rule-based review, one check per thing the brief cares about.

        The item count is checked against what research could actually find. A
        thin week cannot be revised into a full one, so demanding five items
        when three survived would block the issue for no reason.
        """
        items = draft.get("items", [])
        issues: list[str] = []
        strengths: list[str] = []
        suggestions: list[str] = []

        expected = min(pool_size, MIN_ITEMS)
        if len(items) > MAX_ITEMS:
            issues.append(f"{len(items)} items, but the brief asks for {MIN_ITEMS} to {MAX_ITEMS}.")
            suggestions.append(f"drop the weakest items until {MAX_ITEMS} remain.")
        elif len(items) < expected:
            issues.append(f"only {len(items)} items, but {pool_size} stories were available.")
            suggestions.append("use every story research found before dropping one.")
        elif pool_size < MIN_ITEMS:
            strengths.append(
                f"only {pool_size} stories survived research, and all {len(items)} are in the issue."
            )
        else:
            strengths.append(f"{len(items)} items, inside the {MIN_ITEMS} to {MAX_ITEMS} range.")

        urls = [item.get("url", "") for item in items]
        if len(set(urls)) != len(urls):
            issues.append("the same article appears more than once.")
            suggestions.append("keep one entry per article.")

        subject = draft.get("subject", "").strip()
        if not subject:
            issues.append("the subject line is empty.")
            suggestions.append("write a subject under 72 characters.")
        elif len(subject) > SUBJECT_LIMIT:
            issues.append(f"the subject is {len(subject)} characters, over the {SUBJECT_LIMIT} limit.")
            suggestions.append("shorten the subject.")

        if not draft.get("preheader", "").strip():
            issues.append("there is no preheader.")
            suggestions.append("add one sentence that adds to the subject.")

        if len(draft.get("intro", "")) < 120:
            issues.append("the intro is too short to set up the issue.")
            suggestions.append("write two or three sentences of intro.")

        thin = [item.get("title", "?") for item in items if len(item.get("summary", "")) < 80]
        if thin:
            issues.append(f"{len(thin)} summaries are under 80 characters, for example {thin[0]!r}.")
            suggestions.append("give every item two or three sentences of summary.")

        vague = [item.get("title", "?") for item in items if len(item.get("why_it_matters", "")) < 20]
        if vague:
            issues.append(f"{len(vague)} items have no real 'why it matters' line.")
            suggestions.append("say what each story changes for someone building agents.")

        if not issues:
            strengths.append("every item has a link, a summary and a reason to care.")

        score = max(1, 10 - 2 * len(issues))
        return Critique(
            score=score,
            verdict="ready" if score >= min_score and not issues else "revise",
            strengths=strengths,
            issues=issues,
            suggestions=suggestions,
        )

    def fill_items(self, goal: str, articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
        items = []
        for index, article in enumerate(articles):
            items.append(
                {
                    "title": article.get("title", ""),
                    "url": article.get("url", ""),
                    "source": article.get("source", ""),
                    "summary": (article.get("summary") or article.get("snippet") or "").strip(),
                    "why_it_matters": FRAMINGS[index % len(FRAMINGS)],
                }
            )
        return items

    def revise_newsletter(
        self, goal: str, draft: Draft, critique: Critique, *, notes: str = ""
    ) -> Draft:
        """Apply the fixes its own checks can make mechanically.

        Free-text notes are not interpreted: only a real model can rewrite prose
        from a comment. The mock fixes structure.
        """
        revised = dict(draft)

        seen: set[str] = set()
        items = []
        for item in draft.get("items", []):
            url = item.get("url", "")
            if url in seen:
                continue
            seen.add(url)
            items.append(dict(item))

        if len(items) > MAX_ITEMS:
            items = items[:MAX_ITEMS]

        for index, item in enumerate(items):
            if len(item.get("summary", "")) < 80:
                item["summary"] = (item.get("summary", "").strip() + " The article has the details.").strip()
            if len(item.get("why_it_matters", "")) < 20:
                item["why_it_matters"] = FRAMINGS[index % len(FRAMINGS)]

        revised["items"] = items

        if len(items) != len(draft.get("items", [])):
            # The subject and intro count the items, so both have to follow the trim.
            revised["subject"] = fix_story_count(revised.get("subject", ""), len(items))
            revised["intro"] = fix_story_count(revised.get("intro", ""), len(items))

        subject = revised.get("subject", "").strip()
        if len(subject) > SUBJECT_LIMIT:
            revised["subject"] = subject[: SUBJECT_LIMIT - 3].rstrip(" ,;:-") + "..."
        if not revised.get("preheader"):
            revised["preheader"] = "The week in AI agents, in plain language."
        if len(revised.get("intro", "")) < 120:
            revised["intro"] = (
                revised.get("intro", "").strip()
                + " Each item links to the original reporting; nothing here is summarised from a summary."
            ).strip()

        return Draft(**revised)


def build_llm(settings) -> LLM:
    """Pick the model implementation the settings ask for."""
    if settings.provider == "gemini":
        return GeminiLLM(api_key=settings.api_key or "", model=settings.model)
    return MockLLM()


def _loads_json(text: str) -> dict[str, Any]:
    """Parse JSON that may arrive inside a code fence or with stray prose."""
    if not text or not text.strip():
        raise ValueError("empty response")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found in the response")
    return json.loads(cleaned[start : end + 1])


def _clean_draft(raw: dict[str, Any]) -> Draft:
    items = []
    for item in _as_list(raw.get("items")):
        if not isinstance(item, dict):
            continue
        title = _as_text(item.get("title"))
        url = _as_text(item.get("url"))
        if not title or not url:
            continue
        items.append(
            {
                "title": title,
                "url": url,
                "source": _as_text(item.get("source")),
                "summary": _as_text(item.get("summary")),
                "why_it_matters": _as_text(item.get("why_it_matters")),
            }
        )
    return Draft(
        subject=_as_text(raw.get("subject")),
        preheader=_as_text(raw.get("preheader")),
        intro=_as_text(raw.get("intro")),
        items=items,
        closing=_as_text(raw.get("closing")),
    )


def _clean_critique(raw: dict[str, Any], *, min_score: int) -> Critique:
    try:
        score = int(raw.get("score", 0))
    except (TypeError, ValueError):
        score = 0
    score = max(1, min(10, score))
    verdict = _as_text(raw.get("verdict")).lower()
    if verdict not in {"ready", "revise"}:
        verdict = "ready" if score >= min_score else "revise"
    return Critique(
        score=score,
        verdict=verdict,
        strengths=[_as_text(s) for s in _as_list(raw.get("strengths"))],
        issues=[_as_text(s) for s in _as_list(raw.get("issues"))],
        suggestions=[_as_text(s) for s in _as_list(raw.get("suggestions"))],
    )


def _as_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ("" if value is None else str(value))


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def fix_story_count(text: str, count: int) -> str:
    """Update "8 stories" to "7 stories" after items are dropped or restored."""
    return re.sub(r"\b\d+(?=\s+stories)", str(count), text)


def _strip_headline(summary: str, title: str) -> str:
    """Drop a first sentence that only repeats the headline."""
    if not summary:
        return ""
    first, separator, rest = summary.partition(". ")
    if separator and rest and _overlap(first, title) > 0.6:
        return rest.strip()
    return summary


def _overlap(left: str, right: str) -> float:
    left_words = set(re.findall(r"[a-z0-9]+", left.lower()))
    right_words = set(re.findall(r"[a-z0-9]+", right.lower()))
    if not left_words or not right_words:
        return 0.0
    return len(left_words & right_words) / len(left_words | right_words)


def _topic(goal: str) -> str:
    """Pull the subject of the newsletter out of the goal sentence."""
    text = re.sub(r"\s+", " ", goal).strip().rstrip(".")
    match = re.search(
        r"\b(?:on|about|covering|for)\s+(.+?)(?:\s+and\s+(?:send|share|email|deliver)\b|$)",
        text,
        re.IGNORECASE,
    )
    topic = (match.group(1) if match else text).strip(" .")
    return topic[:90] or "AI agents"


def _today_label() -> str:
    return date.today().strftime("%d %B %Y")
