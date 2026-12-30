"""The dictionary the graph passes between nodes.

Each node reads a few keys and returns only the ones it changed, so these
TypedDicts are the contract between nodes.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

Mode = Literal["autonomous", "hitl"]


class Plan(TypedDict, total=False):
    """What the agent decided to research before it started."""

    queries: list[str]
    audience: str
    tone: str
    sections: list[str]
    notes: str


class Article(TypedDict, total=False):
    """One candidate story, after search and reading."""

    title: str
    url: str
    source: str
    published: str
    snippet: str
    summary: str


class NewsletterItem(TypedDict, total=False):
    title: str
    url: str
    source: str
    summary: str
    why_it_matters: str


class Draft(TypedDict, total=False):
    subject: str
    preheader: str
    intro: str
    items: list[NewsletterItem]
    closing: str


class Critique(TypedDict, total=False):
    """The agent's review of its own draft."""

    score: int
    verdict: str  # "ready" or "revise"
    strengths: list[str]
    issues: list[str]
    suggestions: list[str]


class AgentState(TypedDict, total=False):
    """The full graph state."""

    goal: str
    mode: Mode

    plan: Plan
    articles: list[Article]

    draft: Draft
    critique: Critique
    critiques: list[dict[str, Any]]  # one entry per review round

    revisions: int
    human_rounds: int
    human_approved: bool
    human_notes: str

    final: dict[str, Any]
    trace: list[dict[str, Any]]
