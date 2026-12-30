"""The entry point: run_newsletter_agent(goal) does the whole job in one call.

Human-in-the-loop needs one more step by definition, so it has two shapes:

    # with a callback: still one call, the callback answers the review
    run_newsletter_agent(goal, mode="hitl", review_handler=ask_the_user)

    # without one: the call returns as soon as the agent needs a decision
    run = run_newsletter_agent(goal, mode="hitl")
    if run.needs_review:
        run = run.resume({"action": "approve"})

The Streamlit app uses the second shape, because a web page cannot block on
input() the way a terminal can.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from langgraph.types import Command

from .config import Settings
from .graph import PipelineError, build_graph
from .llm import LLMError, build_llm

log = logging.getLogger(__name__)

ReviewHandler = Callable[[dict[str, Any]], dict[str, Any]]
StepCallback = Callable[[dict[str, Any]], None]


@dataclass
class NewsletterRun:
    """Everything one run produced, plus a handle to continue it."""

    goal: str
    mode: str
    status: str  # "finished", "awaiting_review" or "failed"
    plan: dict[str, Any] = field(default_factory=dict)
    articles: list[dict[str, Any]] = field(default_factory=list)
    draft: dict[str, Any] = field(default_factory=dict)
    critique: dict[str, Any] = field(default_factory=dict)
    critiques: list[dict[str, Any]] = field(default_factory=list)
    revisions: int = 0
    final: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)
    review_request: dict[str, Any] | None = None
    error: str | None = None

    _graph: Any = None
    _config: dict[str, Any] = field(default_factory=dict)
    _review_handler: ReviewHandler | None = None
    _on_step: StepCallback | None = None

    @property
    def needs_review(self) -> bool:
        return self.status == "awaiting_review"

    @property
    def subject(self) -> str:
        return self.final.get("subject") or self.draft.get("subject", "")

    def resume(self, decision: dict[str, Any]) -> "NewsletterRun":
        """Continue a paused run with a human decision."""
        if not self.needs_review:
            raise RuntimeError(f"this run is {self.status}, there is nothing to resume")
        state = self._graph.invoke(Command(resume=decision), self._config)
        return _drive(
            state,
            graph=self._graph,
            config=self._config,
            goal=self.goal,
            mode=self.mode,
            review_handler=self._review_handler,
            on_step=self._on_step,
        )

    def to_dict(self) -> dict[str, Any]:
        """A JSON-friendly view, handy for tests and for logging a run."""
        return {
            "goal": self.goal,
            "mode": self.mode,
            "status": self.status,
            "subject": self.subject,
            "items": len(self.draft.get("items", [])),
            "revisions": self.revisions,
            "critiques": self.critiques,
            "files": {
                "markdown": self.final.get("markdown_path"),
                "html": self.final.get("html_path"),
            },
            "error": self.error,
        }


def run_newsletter_agent(
    goal: str,
    mode: str = "autonomous",
    *,
    settings: Settings | None = None,
    review_handler: ReviewHandler | None = None,
    on_step: StepCallback | None = None,
) -> NewsletterRun:
    """Run the newsletter agent from a plain-English goal.

    Args:
        goal: what to write, e.g. "Create a weekly newsletter on latest AI agent news".
        mode: "autonomous" runs straight through; "hitl" pauses before delivery.
        settings: overrides for config; read from .env when omitted.
        review_handler: called with the draft when the graph pauses. Return
            {"action": "approve"} or {"action": "revise", "notes": "..."}.
        on_step: called with each trace entry as it happens, for live output.
    """
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("goal must be a non-empty sentence")
    if mode not in {"autonomous", "hitl"}:
        raise ValueError("mode must be 'autonomous' or 'hitl'")

    settings = settings or Settings.from_env()
    llm = build_llm(settings)
    graph = build_graph(settings, llm, on_step=on_step)
    config = {"configurable": {"thread_id": "run-" + uuid.uuid4().hex[:8]}}

    initial: dict[str, Any] = {
        "goal": goal.strip(),
        "mode": mode,
        "revisions": 0,
        "human_rounds": 0,
        "human_approved": False,
        "critiques": [],
        "trace": [],
    }

    try:
        state = graph.invoke(initial, config)
    except (PipelineError, LLMError) as exc:
        return NewsletterRun(
            goal=goal.strip(),
            mode=mode,
            status="failed",
            error=str(exc),
            _graph=graph,
            _config=config,
            _review_handler=review_handler,
            _on_step=on_step,
        )

    return _drive(
        state,
        graph=graph,
        config=config,
        goal=goal.strip(),
        mode=mode,
        review_handler=review_handler,
        on_step=on_step,
    )


def _drive(
    state: dict[str, Any],
    *,
    graph,
    config: dict[str, Any],
    goal: str,
    mode: str,
    review_handler: ReviewHandler | None,
    on_step: StepCallback | None,
) -> NewsletterRun:
    """Follow the graph until it finishes or needs a human."""
    while True:
        pending = state.get("__interrupt__") or []
        if not pending:
            return _from_state(state, graph, config, goal, mode, review_handler, on_step, "finished")

        payload = pending[0].value
        if review_handler is None:
            return _from_state(
                state,
                graph,
                config,
                goal,
                mode,
                review_handler,
                on_step,
                "awaiting_review",
                review_request=payload,
            )

        try:
            decision = review_handler(payload)
        except Exception as exc:
            log.exception("review handler failed")
            return _from_state(
                state,
                graph,
                config,
                goal,
                mode,
                review_handler,
                on_step,
                "failed",
                error=f"review handler failed: {exc}",
            )

        if not isinstance(decision, dict):
            decision = {"action": "approve"}

        try:
            state = graph.invoke(Command(resume=decision), config)
        except (PipelineError, LLMError) as exc:
            return _from_state(state, graph, config, goal, mode, review_handler, on_step, "failed", error=str(exc))


def _from_state(
    state: dict[str, Any],
    graph,
    config: dict[str, Any],
    goal: str,
    mode: str,
    review_handler: ReviewHandler | None,
    on_step: StepCallback | None,
    status: str,
    *,
    review_request: dict[str, Any] | None = None,
    error: str | None = None,
) -> NewsletterRun:
    return NewsletterRun(
        goal=goal,
        mode=mode,
        status=status,
        plan=state.get("plan", {}),
        articles=state.get("articles", []),
        draft=state.get("draft", {}),
        critique=state.get("critique", {}),
        critiques=state.get("critiques", []),
        revisions=state.get("revisions", 0),
        final=state.get("final", {}),
        trace=state.get("trace", []),
        review_request=review_request,
        error=error,
        _graph=graph,
        _config=config,
        _review_handler=review_handler,
        _on_step=on_step,
    )
