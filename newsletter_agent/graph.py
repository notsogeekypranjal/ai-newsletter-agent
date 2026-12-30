"""The LangGraph pipeline.

plan -> research -> write -> critique -> revise -> human_review -> deliver.

The edge out of critique is what makes this an agent and not a script: a draft
that is not ready goes back for another revision, up to a limit, and only then
out. Human-in-the-loop mode stops before delivery on interrupt(); the graph is
compiled with a checkpointer because that saved state is what lets a web page
show the draft, take a click, and resume the same run.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import tools
from .config import MAX_ITEMS, MIN_ITEMS, Settings
from .llm import LLM, fix_story_count
from .state import AgentState, Draft

log = logging.getLogger(__name__)

StepCallback = Callable[[dict[str, Any]], None]

# Second-pass queries for a week where the planned angles came back short.
FALLBACK_QUERIES = ("agentic AI", "LLM agents", "AI agents production")


class PipelineError(RuntimeError):
    """The run cannot continue, and the message says why in plain language."""


def build_graph(settings: Settings, llm: LLM, on_step: StepCallback | None = None):
    """Build and compile the graph.

    Nodes are closures so they can use the settings, the model and the step
    callback without threading them through the state.
    """

    def plan(state: AgentState) -> dict[str, Any]:
        goal = state["goal"]
        result = llm.plan_research(goal, today=_today())
        entry = _entry(
            "plan",
            "Planned %d searches: %s" % (len(result["queries"]), "; ".join(result["queries"])),
            model=llm.name,
        )
        return {"plan": result, "trace": _push(state, [entry], on_step)}

    def research(state: AgentState) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        queries = state.get("plan", {}).get("queries", [])[:4]
        hits = _search_all(
            queries,
            lookback_days=settings.lookback_days,
            offline=settings.offline,
            entries=entries,
        )
        if not hits:
            raise PipelineError(
                "Research found no articles. Check the network connection, or set "
                "NEWSLETTER_OFFLINE=1 to run against the bundled snapshot."
            )

        articles = _select(
            _read_all(hits[: settings.max_candidates], offline=settings.offline, entries=entries),
            min_relevance=settings.min_relevance,
            entries=entries,
        )

        # A thin week cannot be revised into a full one, so before settling for a
        # short issue, search again wider. The relevance rules stay as they are:
        # widening finds more stories, it does not lower the bar.
        if len(articles) < MIN_ITEMS:
            entries.append(
                _entry(
                    "research",
                    "Only %d stories survived, searching wider" % len(articles),
                    level="warning",
                )
            )
            known = {article.get("url") for article in articles}
            fresh = [
                hit
                for hit in _search_all(
                    [q for q in FALLBACK_QUERIES if q.lower() not in {u.lower() for u in queries}][:2],
                    lookback_days=settings.lookback_days * 3,
                    offline=settings.offline,
                    entries=entries,
                )
                if hit.get("url") not in known
            ]
            if fresh:
                # Additive on purpose: re-selecting the articles already kept
                # re-scores them against a summary that has since been
                # rewritten, and the wider set can collapse one in dedupe. A
                # pass meant to widen the pool must never shrink it.
                known = {article.get("url") for article in articles}
                added = _select(
                    _read_all(
                        fresh[: settings.max_candidates],
                        offline=settings.offline,
                        entries=entries,
                    ),
                    min_relevance=settings.min_relevance,
                    entries=entries,
                )
                articles = articles + [a for a in added if a.get("url") not in known]
                articles.sort(
                    key=lambda a: (a.get("relevance", 0), a.get("published", "")), reverse=True
                )

        if not articles:
            raise PipelineError(
                "Research found articles but none of them were about AI agents. "
                "Try a more specific goal, or raise the lookback window."
            )
        if len(articles) < MIN_ITEMS:
            entries.append(
                _entry(
                    "research",
                    "Only %d relevant stories in the window; the issue carries all of them"
                    % len(articles),
                    level="warning",
                )
            )
        entries.append(_entry("research", "Keeping %d articles to write from" % len(articles)))
        return {"articles": articles, "trace": _push(state, entries, on_step)}

    def write(state: AgentState) -> dict[str, Any]:
        pool = state["articles"]
        draft = llm.write_newsletter(state["goal"], state.get("plan", {}), pool, pool_size=len(pool))
        draft, added = _top_up(draft, pool, llm, state["goal"])
        draft, repaired, dropped = _repair_links(draft, pool)
        if dropped:
            # Fill the gap with stories the writer never mentioned, then check
            # those links too, so a repaired draft still meets the brief.
            draft, more = _top_up(draft, pool, llm, state["goal"])
            added.extend(more)
            draft, extra_fixes, dropped = _repair_links(draft, pool)
            repaired += extra_fixes
        entries = [
            _entry(
                "write",
                "Drafted %d items, subject %r" % (len(draft["items"]), draft["subject"]),
                model=llm.name,
            )
        ]
        if added:
            entries.append(
                _entry(
                    "write",
                    "Added %d stor%s the writer left out: %s"
                    % (len(added), "y" if len(added) == 1 else "ies", "; ".join(added)),
                    model=llm.name,
                )
            )
        if repaired:
            entries.append(
                _entry(
                    "write",
                    "Repaired %d link%s the writer made up instead of copying"
                    % (repaired, "" if repaired == 1 else "s"),
                    level="warning",
                )
            )
        if dropped:
            entries.append(
                _entry(
                    "write",
                    "Dropped %d item%s with no matching source: %s"
                    % (len(dropped), "" if len(dropped) == 1 else "s", "; ".join(dropped)),
                    level="warning",
                )
            )
        return {"draft": draft, "trace": _push(state, entries, on_step)}

    def critique(state: AgentState) -> dict[str, Any]:
        pool_size = len(state.get("articles", []))
        result = llm.critique_newsletter(
            state["goal"], state["draft"], min_score=settings.min_score, pool_size=pool_size
        )
        # A model will call a four item draft ready when it reads well. The
        # brief's range is not a matter of taste, so the count is checked here
        # too and a short issue goes back for a revision either way.
        for issue, fix in _count_issues(state["draft"], pool_size):
            if not any("item" in existing.lower() for existing in result["issues"]):
                result["issues"].append(issue)
                result["suggestions"].append(fix)
        if result["issues"] and result["verdict"] == "ready":
            result["verdict"] = "revise"
        round_number = len(state.get("critiques", [])) + 1
        record = {
            "round": round_number,
            "score": result["score"],
            "verdict": result["verdict"],
            "strengths": result["strengths"],
            "issues": result["issues"],
            "suggestions": result["suggestions"],
        }
        entry = _entry(
            "critique",
            "Review %d: %d/10, %s%s"
            % (
                round_number,
                result["score"],
                result["verdict"],
                " (%d issue%s)" % (len(result["issues"]), "" if len(result["issues"]) == 1 else "s"),
            ),
            model=llm.name,
            score=result["score"],
        )
        return {
            "critique": result,
            "critiques": state.get("critiques", []) + [record],
            "trace": _push(state, [entry], on_step),
        }

    def revise(state: AgentState) -> dict[str, Any]:
        current = state.get("critique", {})
        previous = state["draft"]
        revised = llm.revise_newsletter(
            state["goal"], previous, current, notes=state.get("human_notes", "")
        )
        revised, repaired, dropped = _repair_links(revised, state.get("articles", []))
        count = state.get("revisions", 0) + 1

        # A revision may trim an over-long draft, but below the minimum it is
        # deleting stories instead of fixing them, and the issue gets thinner
        # every round. Keep every story and take the rewrites that did arrive.
        floor = min(len(previous.get("items", [])), MIN_ITEMS)
        if len(revised.get("items", [])) < floor:
            merged = _keep_stories(previous, revised)
            entry = _entry(
                "revise",
                "Revision %d lost stories (%d -> %d); kept all %d and applied the fixes it could"
                % (count, len(previous.get("items", [])), len(revised.get("items", [])), len(merged["items"])),
                model=llm.name,
                level="warning",
            )
            return {"draft": merged, "revisions": count, "trace": _push(state, [entry], on_step)}

        entry = _entry(
            "revise",
            "Revision %d: applied %d fixes, %d items now"
            % (count, len(current.get("suggestions", [])), len(revised["items"])),
            model=llm.name,
        )
        entries = [entry]
        if repaired or dropped:
            entries.append(
                _entry(
                    "revise",
                    "Revision %d: repaired %d link%s, dropped %d item%s with no source"
                    % (count, repaired, "" if repaired == 1 else "s",
                       len(dropped), "" if len(dropped) == 1 else "s"),
                    model=llm.name,
                    level="warning",
                )
            )
        return {"draft": revised, "revisions": count, "trace": _push(state, entries, on_step)}

    def human_review(state: AgentState) -> dict[str, Any]:
        """Stop here in human-in-the-loop mode and wait for a decision."""
        decision = interrupt(
            {
                "draft": state["draft"],
                "critique": state["critique"],
                "revision": state.get("revisions", 0),
            }
        )
        decision = decision or {}
        action = str(decision.get("action", "approve")).lower()
        notes = str(decision.get("notes", "")).strip()
        rounds = state.get("human_rounds", 0)

        if action == "revise" and rounds < settings.max_human_rounds:
            entry = _entry(
                "human_review",
                "Reviewer asked for changes: %r" % (notes[:120] or "(no notes)"),
            )
            return {
                "human_notes": notes,
                "human_rounds": rounds + 1,
                "human_approved": False,
                "trace": _push(state, [entry], on_step),
            }

        entry = _entry("human_review", "Reviewer approved the draft")
        return {"human_approved": True, "trace": _push(state, [entry], on_step)}

    def deliver(state: AgentState) -> dict[str, Any]:
        now = datetime.now()
        rendered = tools.render_newsletter(state["draft"], goal=state["goal"], generated_at=now)

        output_dir = Path(settings.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = "newsletter_" + now.strftime("%Y-%m-%d_%H%M%S")
        markdown_path = output_dir / f"{stem}.md"
        html_path = output_dir / f"{stem}.html"
        markdown_path.write_text(rendered["markdown"], encoding="utf-8")
        html_path.write_text(rendered["html"], encoding="utf-8")

        final = {
            "subject": rendered["subject"],
            "item_count": len(state["draft"].get("items", [])),
            "markdown_path": str(markdown_path),
            "html_path": str(html_path),
            "markdown": rendered["markdown"],
            "html": rendered["html"],
            "plain": rendered["plain"],
            "generated_at": now.isoformat(timespec="seconds"),
            "delivery": "simulated: files written, no email sent",
        }
        review = state.get("critique", {})
        review_open = review.get("verdict") == "revise"
        final["review_status"] = "open" if review_open else "passed"

        entries = [
            _entry(
                "deliver",
                "Saved %s and %s; simulated send of %d items"
                % (markdown_path.name, html_path.name, final["item_count"]),
                tool="render_newsletter",
            )
        ]
        if review_open:
            # The revision budget ran out with notes still open. Say so rather
            # than implying the issue passed review.
            entries.append(
                _entry(
                    "deliver",
                    "Delivered with the review still open: %d issue(s) after %d revision(s)"
                    % (len(review.get("issues", [])), state.get("revisions", 0)),
                    level="warning",
                )
            )
        return {"final": final, "trace": _push(state, entries, on_step)}

    def after_critique(state: AgentState) -> str:
        """Good enough, or out of revision budget: move on. Otherwise revise."""
        verdict = state.get("critique", {}).get("verdict", "revise")
        revisions = state.get("revisions", 0)

        if verdict == "ready" or revisions >= settings.max_revisions:
            if state.get("mode") == "hitl" and not state.get("human_approved"):
                return "human_review"
            return "deliver"
        return "revise"

    def after_human_review(state: AgentState) -> str:
        return "deliver" if state.get("human_approved") else "revise"

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("research", research)
    graph.add_node("write", write)
    graph.add_node("critique", critique)
    graph.add_node("revise", revise)
    graph.add_node("human_review", human_review)
    graph.add_node("deliver", deliver)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "write")
    graph.add_edge("write", "critique")
    graph.add_conditional_edges(
        "critique",
        after_critique,
        {"revise": "revise", "human_review": "human_review", "deliver": "deliver"},
    )
    graph.add_edge("revise", "critique")
    graph.add_conditional_edges(
        "human_review", after_human_review, {"revise": "revise", "deliver": "deliver"}
    )
    graph.add_edge("deliver", END)

    return graph.compile(checkpointer=InMemorySaver())


def _search_all(
    queries: list[str],
    *,
    lookback_days: int,
    offline: bool,
    entries: list[dict[str, Any]],
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Run every query, keep going when one source fails, and dedupe by URL."""
    hits: list[dict[str, Any]] = []
    for query in queries:
        try:
            found = tools.search_news(
                query, limit=limit, lookback_days=lookback_days, offline=offline
            )
        except tools.ToolError as exc:
            entries.append(
                _entry(
                    "research",
                    "Search failed for %r: %s" % (query, exc),
                    tool="search_news",
                    level="warning",
                )
            )
            continue
        entries.append(
            _entry(
                "research",
                "%d results for %r" % (len(found), query),
                tool="search_news",
                count=len(found),
            )
        )
        hits.extend(found)
    return _unique(hits)


def _read_all(
    hits: list[dict[str, Any]], *, offline: bool, entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Download each article and summarise it locally, so research costs no tokens."""
    articles: list[dict[str, Any]] = []
    for hit in hits:
        text, readable = "", False
        try:
            page = tools.fetch_article(hit["url"], offline=offline)
            text, readable = page["text"], page["ok"]
        except tools.ToolError as exc:
            entries.append(
                _entry(
                    "research",
                    "Could not read %s: %s" % (hit["url"], exc),
                    tool="fetch_article",
                    level="warning",
                )
            )

        # When the page is a paywall or a JavaScript shell, fall back to the
        # snippet the search engine already gave us.
        source_text = text if readable else (hit.get("snippet") or hit.get("title", ""))
        summary = tools.summarize_text(source_text, max_sentences=3) if source_text else ""
        entries.append(
            _entry(
                "research",
                "Read %r (%d characters)" % (hit["title"][:70], len(text)),
                tool="fetch_article",
                readable=readable,
            )
        )
        articles.append(
            {**hit, "summary": summary or hit.get("snippet", ""), "readable": readable}
        )
    return articles


def _select(
    articles: list[dict[str, Any]],
    *,
    min_relevance: int,
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the stories that belong in this newsletter and say why the rest did not.

    The rules live in tools.score_relevance. A story we could not read and that
    has no usable snippet gives the writer nothing, so those go first, unless
    that would leave too few to write from.
    """
    usable = [article for article in articles if len(article.get("summary", "")) >= 60]
    if len(usable) >= MIN_ITEMS:
        articles = usable

    kept: list[dict[str, Any]] = []
    for article in articles:
        score, reasons = tools.score_relevance(article)
        article["relevance"] = score
        if score >= min_relevance:
            kept.append(article)
        else:
            entries.append(
                _entry(
                    "research",
                    "Dropped %r (%s)" % (article["title"][:70], "; ".join(reasons) or "no agent angle"),
                    level="warning",
                )
            )

    before = len(kept)
    kept = tools.dedupe_stories(kept)
    if len(kept) < before:
        dropped = before - len(kept)
        entries.append(
            _entry("research", "Dropped %d duplicate stor%s" % (dropped, "y" if dropped == 1 else "ies"))
        )

    kept.sort(key=lambda a: (a.get("relevance", 0), a.get("published", "")), reverse=True)
    return kept


def _count_issues(draft: Draft, pool_size: int) -> list[tuple[str, str]]:
    """The item count the issue needs, given what research could actually find."""
    count = len(draft.get("items", []))
    expected = min(pool_size, MIN_ITEMS)
    if count > MAX_ITEMS:
        return [(f"{count} items, but the brief asks for {MIN_ITEMS} to {MAX_ITEMS}.",
                 f"drop the weakest items until {MAX_ITEMS} remain.")]
    if count < expected:
        return [(f"only {count} items, but {pool_size} stories were available.",
                 "use every story research found before dropping one.")]
    return []


def _top_up(
    draft: Draft, pool: list[dict[str, Any]], llm: LLM, goal: str
) -> tuple[Draft, list[str]]:
    """Add the stories the writer left out, up to what the pool supports.

    Which stories to include is the model's judgment, but how many is the
    brief's requirement. The pool has already been scored and summarised, so a
    story the writer skipped can be written in without another research pass.
    """
    wanted = min(len(pool), MIN_ITEMS)
    have = {item.get("url") for item in draft.get("items", [])}
    room = max(0, wanted - len(draft.get("items", [])))
    missing = [article for article in pool if article.get("url") not in have][:room]
    if not missing:
        return draft, []

    filled = [item for item in llm.fill_items(goal, missing) if item.get("url")]
    if not filled:
        return draft, []

    topped = dict(draft)
    topped["items"] = list(draft.get("items", [])) + filled
    topped["subject"] = fix_story_count(topped.get("subject", ""), len(topped["items"]))
    topped["intro"] = fix_story_count(topped.get("intro", ""), len(topped["items"]))
    return topped, [item.get("title", "") for item in filled]


def _title_key(title: str) -> str:
    """Lowercase words only, so two spellings of a headline compare equal."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).split())


def _overlap(left: str, right: str) -> float:
    """Share of the shorter headline's words that also appear in the other."""
    a = set(_title_key(left).split())
    b = set(_title_key(right).split())
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _repair_links(
    draft: Draft, pool: list[dict[str, Any]]
) -> tuple[Draft, int, list[str]]:
    """Point every item at a real article from the pool.

    The writer is told to copy URLs and still sometimes emits a placeholder of
    its own invention. A newsletter whose links go nowhere is worse than a
    shorter one, so each item is matched back to its source by headline, and an
    item with no matching source is dropped rather than published with a dead
    link.
    """
    real = {article.get("url") for article in pool if article.get("url")}
    by_title = {_title_key(a.get("title", "")): a for a in pool if a.get("title")}
    items: list[dict[str, Any]] = []
    repaired = 0
    dropped: list[str] = []

    for item in draft.get("items", []):
        url = (item.get("url") or "").strip()
        if url in real:
            items.append(item)
            continue

        title = item.get("title", "")
        match = by_title.get(_title_key(title))
        if match is None and pool:
            best = max(pool, key=lambda a: _overlap(title, a.get("title", "")))
            if _overlap(title, best.get("title", "")) >= 0.6:
                match = best
        if match is None or not match.get("url"):
            dropped.append(title or "(untitled)")
            continue

        fixed = dict(item)
        fixed["url"] = match["url"]
        if match.get("source"):
            fixed["source"] = match["source"]
        items.append(fixed)
        repaired += 1

    if not repaired and not dropped:
        return draft, 0, []

    patched = dict(draft)
    patched["items"] = items
    return patched, repaired, dropped


def _keep_stories(previous: Draft, revised: Draft) -> Draft:
    """Take the revised text where it exists and keep the stories it dropped.

    A model told to fix one weak item will sometimes delete it instead. The
    issue is better off with the rewritten items plus the ones that were fine,
    which is also what stops the loop from shipping a thinner issue each round.
    """
    by_url = {item.get("url"): item for item in revised.get("items", [])}
    items = [by_url.pop(item.get("url"), item) for item in previous.get("items", [])]
    items.extend(by_url.values())
    items = items[:MAX_ITEMS]

    draft = dict(revised)
    draft["items"] = items
    if len(items) != len(revised.get("items", [])):
        draft["subject"] = fix_story_count(draft.get("subject", ""), len(items))
        draft["intro"] = fix_story_count(draft.get("intro", ""), len(items))
    return draft


def _entry(step: str, message: str, *, tool: str | None = None, level: str = "info", **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"step": step, "message": message, "level": level}
    if tool:
        entry["tool"] = tool
    entry.update(extra)
    return entry


def _push(
    state: AgentState, entries: list[dict[str, Any]], on_step: StepCallback | None
) -> list[dict[str, Any]]:
    """Append to the trace and report each new step to the caller."""
    trace = list(state.get("trace", []))
    for entry in entries:
        trace.append(entry)
        if on_step is not None:
            try:
                on_step(entry)
            except Exception:  # a broken UI callback must not kill the run
                log.exception("step callback failed")
    return trace


def _unique(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique = []
    for hit in hits:
        key = hit.get("url", "").rstrip("/").lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(hit)
    return unique


def _today() -> str:
    return datetime.now().strftime("%d %B %Y")
