"""Checks for every requirement in the brief.

    python tests/test_pipeline.py

Everything runs against the bundled article snapshot and the mock writer, so the
suite needs no API key and no network. Each test gets its own output directory,
so a failing test cannot leave files behind.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from newsletter_agent import Settings, run_newsletter_agent  # noqa: E402
from newsletter_agent import tools  # noqa: E402

GOAL = "Create a weekly newsletter on latest AI agent news and send it to our subscribers."


def offline_settings(output_dir: Path, **overrides) -> Settings:
    """Mock writer, bundled articles, output into a temporary directory."""
    return Settings.from_env(provider="mock", offline=True, output_dir=output_dir, **overrides)


def patch_tools(monkeypatch, **replacements):
    """Swap tool functions for the length of one test, then put them back."""
    saved = {name: getattr(tools, name) for name in replacements}
    for name, value in replacements.items():
        setattr(tools, name, value)
    monkeypatch.append(lambda: [setattr(tools, k, v) for k, v in saved.items()])


def run_graph(settings: Settings, llm=None, **initial):
    """Invoke the compiled graph directly, for tests that need a stub model."""
    from newsletter_agent.graph import build_graph
    from newsletter_agent.llm import build_llm

    graph = build_graph(settings, llm or build_llm(settings))
    state = {
        "goal": GOAL,
        "mode": "autonomous",
        "revisions": 0,
        "human_rounds": 0,
        "critiques": [],
        "trace": [],
    }
    state.update(initial)
    return graph.invoke(state, {"configurable": {"thread_id": "test"}})


def fixture_hits(count: int) -> list[dict]:
    """A fixed number of snapshot articles, for tests that control the pool."""
    return [dict(item) for item in tools._load_fixtures()[:count]]


def test_one_call_runs_the_whole_job(output_dir: Path) -> None:
    """The brief's contract: run_newsletter_agent(goal), nothing else required."""
    import inspect

    signature = inspect.signature(run_newsletter_agent)
    parameters = list(signature.parameters.values())
    assert parameters[0].name == "goal", "goal must be the first parameter"
    assert all(p.default is not inspect.Parameter.empty for p in parameters[1:]), (
        "every argument except the goal has to be optional"
    )

    saved = {key: os.environ.get(key) for key in ("NEWSLETTER_OFFLINE", "NEWSLETTER_PROVIDER", "NEWSLETTER_OUTPUT_DIR")}
    os.environ.update(
        NEWSLETTER_OFFLINE="1", NEWSLETTER_PROVIDER="mock", NEWSLETTER_OUTPUT_DIR=str(output_dir)
    )
    try:
        run = run_newsletter_agent(GOAL)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    assert run.status == "finished", run.error
    assert Path(run.final["html_path"]).exists()


def test_the_goal_is_used_as_given(output_dir: Path) -> None:
    run = run_newsletter_agent(GOAL, settings=offline_settings(output_dir))
    assert run.goal == GOAL
    assert "AI agent news" in run.draft["subject"], run.draft["subject"]
    assert "Generated " in run.final["markdown"]
    assert GOAL in run.final["markdown"], "the goal should appear in the footer"


def test_the_stages_run_in_order(output_dir: Path) -> None:
    """Multi-step reasoning: plan, research, write, critique, deliver, as stages."""
    run = run_newsletter_agent(GOAL, settings=offline_settings(output_dir))
    stages = [entry["step"] for entry in run.trace]
    for stage in ("plan", "research", "write", "critique", "deliver"):
        assert stage in stages, f"{stage} never ran: {stages}"
    assert stages.index("plan") < stages.index("research") < stages.index("write")
    assert stages.index("write") < stages.index("critique") < stages.index("deliver")
    assert len(set(stages)) >= 5


def test_planning_produces_a_research_plan(output_dir: Path) -> None:
    run = run_newsletter_agent(GOAL, settings=offline_settings(output_dir))
    plan = run.plan
    assert 3 <= len(plan["queries"]) <= 4, plan["queries"]
    assert plan["audience"] and plan["tone"], "the plan should name an audience and a tone"


def test_research_reads_two_public_sources(output_dir: Path) -> None:
    """Bing News RSS and Hacker News are merged, deduped and date filtered."""
    now = datetime.now(timezone.utc)
    recent = format_datetime(now - timedelta(days=1))
    stale = format_datetime(now - timedelta(days=400))
    rss = f"""<rss><channel>
      <item><title>Agents get cheaper - Example Wire</title>
        <link>https://www.bing.com/news/apiclick.aspx?url=https%3A%2F%2Fexample.com%2Fa&amp;c=1</link>
        <pubDate>{recent}</pubDate><description>An agent story.</description></item>
      <item><title>Old agent story - Example Wire</title>
        <link>https://example.com/old</link>
        <pubDate>{stale}</pubDate><description>Too old to use.</description></item>
    </channel></rss>"""
    hn = {
        "hits": [
            {"title": "Agent framework ships", "url": "https://example.org/b",
             "created_at": (now - timedelta(days=1)).isoformat(), "points": 40},
            {"title": "Ignored, no points", "url": "https://example.org/c",
             "created_at": (now - timedelta(days=1)).isoformat(), "points": 0},
        ]
    }

    class _Response:
        def __init__(self, body, is_json=False):
            self.content = body.encode()
            self.text = body
            self._json = hn

        def raise_for_status(self):
            return None

        def json(self):
            return self._json

    def fake_get(url, **kwargs):
        return _Response(rss) if "bing.com" in url else _Response("{}")

    original = tools.requests.get
    tools.requests.get = fake_get
    try:
        hits = tools.search_news("AI agents", limit=5, lookback_days=10)
    finally:
        tools.requests.get = original

    urls = [hit["url"] for hit in hits]
    assert "https://example.com/a" in urls, "the Bing redirect was not unwrapped"
    assert "https://example.org/b" in urls, "Hacker News results are missing"
    assert not any("bing.com" in url for url in urls), "a redirect URL reached the pool"
    assert "https://example.com/old" not in urls, "an article outside the lookback window was kept"
    assert "https://example.org/c" not in urls, "a story with no points was kept"
    assert hits[0]["source"] in {"example.com", "example.org"}


def test_the_issue_has_five_to_seven_items(output_dir: Path) -> None:
    run = run_newsletter_agent(GOAL, settings=offline_settings(output_dir))
    assert 5 <= len(run.draft["items"]) <= 7, len(run.draft["items"])
    assert run.final["item_count"] == len(run.draft["items"])


def test_every_item_has_a_link_a_summary_and_a_reason(output_dir: Path) -> None:
    run = run_newsletter_agent(GOAL, settings=offline_settings(output_dir))
    for item in run.draft["items"]:
        assert item["url"].startswith("http"), item["url"]
        assert len(item["summary"]) >= 80, item["title"]
        assert len(item["why_it_matters"]) >= 20, item["title"]
        assert item["source"], item["title"]


def test_the_newsletter_is_written_as_markdown_and_html(output_dir: Path) -> None:
    run = run_newsletter_agent(GOAL, settings=offline_settings(output_dir))
    markdown = Path(run.final["markdown_path"]).read_text(encoding="utf-8")
    html = Path(run.final["html_path"]).read_text(encoding="utf-8")
    assert markdown.startswith("# "), "markdown should open with the subject"
    assert "Why it matters" in markdown
    assert html.startswith("<!DOCTYPE html>")
    assert "<html lang=" in html
    for item in run.draft["items"]:
        assert item["url"] in markdown and item["url"] in html


def test_the_send_is_simulated(output_dir: Path) -> None:
    run = run_newsletter_agent(GOAL, settings=offline_settings(output_dir))
    final = run.final
    assert final["delivery"].startswith("simulated")
    assert "no email sent" in final["delivery"]
    plain = final["plain"]
    assert plain.startswith(final["subject"])
    for item in run.draft["items"]:
        assert item["url"] in plain, "the plain-text email should carry every link"


def test_the_tools_are_wired_into_the_run(output_dir: Path) -> None:
    """Tool use: search, read, summarise and render all run inside the pipeline."""
    run = run_newsletter_agent(GOAL, settings=offline_settings(output_dir))
    used = {entry.get("tool") for entry in run.trace if entry.get("tool")}
    for name in ("search_news", "fetch_article", "render_newsletter"):
        assert name in used, f"{name} never ran: {used}"

    hits = tools.search_news("AI agents", limit=3, offline=True)
    assert len(hits) == 3
    page = tools.fetch_article(hits[0]["url"], offline=True)
    summary = tools.summarize_text(page["text"] * 3, max_sentences=3)
    assert 0 < len(summary) <= 560
    rendered = tools.render_newsletter(
        {"subject": "s", "items": [], "intro": "i"}, goal=GOAL, generated_at=datetime.now()
    )
    assert rendered["html"].startswith("<!DOCTYPE html>")


def test_self_critique_improves_the_draft(output_dir: Path) -> None:
    """The review is only useful if acting on it changes the draft for the better."""
    from newsletter_agent.llm import MockLLM

    llm = MockLLM()
    articles = tools.search_news("AI agents", limit=10, offline=True)
    draft = llm.write_newsletter(GOAL, {"queries": []}, articles)
    assert len(draft["items"]) > 7, "this test needs a draft that is over the limit"

    first = llm.critique_newsletter(GOAL, draft, min_score=7, pool_size=len(articles))
    assert first["verdict"] == "revise", "an eight item draft should not pass"
    assert first["issues"], "a revise verdict with no issues is not actionable"

    revised = llm.revise_newsletter(GOAL, draft, first)
    second = llm.critique_newsletter(GOAL, revised, min_score=7, pool_size=len(articles))

    assert len(revised["items"]) == 7
    assert second["verdict"] == "ready", second["issues"]
    assert second["score"] > first["score"], "the score should improve after a revision"
    assert "7 stories" in revised["subject"], "the subject should follow the trim"


def test_the_revision_loop_runs_inside_the_pipeline(output_dir: Path) -> None:
    """End to end: an oversized draft is revised, re-reviewed and delivered."""
    cleanup: list = []
    patch_tools(
        cleanup,
        search_news=lambda *a, **k: fixture_hits(10),
        score_relevance=lambda article: (10, []),
    )
    try:
        state = run_graph(offline_settings(output_dir))
    finally:
        for undo in cleanup:
            undo()

    assert state["revisions"] == 1, state["revisions"]
    assert len(state["draft"]["items"]) == 7, len(state["draft"]["items"])
    assert [c["verdict"] for c in state["critiques"]] == ["revise", "ready"]
    assert state["final"]["review_status"] == "passed"
    assert any(entry["step"] == "revise" for entry in state["trace"])


def test_a_thin_pool_still_passes_review(output_dir: Path) -> None:
    """Three good stories and no more: the issue carries three and says so.

    Demanding five items here would leave the review open forever, because a
    revision cannot invent stories the research never found.
    """
    thin = [dict(item) for item in json_fixtures()[:3]]
    assert len(thin) == 3

    cleanup: list = []
    patch_tools(
        cleanup,
        search_news=lambda *a, **k: [dict(item) for item in thin],
        score_relevance=lambda article: (10, []),
    )
    try:
        state = run_graph(offline_settings(output_dir))
    finally:
        for undo in cleanup:
            undo()

    assert len(state["articles"]) == 3, len(state["articles"])
    assert len(state["draft"]["items"]) == 3, len(state["draft"]["items"])
    assert state["critique"]["verdict"] == "ready", state["critique"]["issues"]
    assert state["final"]["review_status"] == "passed"
    assert any("Only 3 relevant stories" in entry["message"] for entry in state["trace"])


def test_widening_never_shrinks_the_pool(output_dir: Path) -> None:
    """The second search pass may only add stories.

    Re-selecting the articles already kept re-scores them against a rewritten
    summary and lets dedupe collapse one, which is how a pass meant to widen a
    thin week ended up returning four stories instead of five.
    """
    narrow = fixture_hits(4)
    wider = fixture_hits(5)
    calls: list[str] = []

    def fake_search(query, **kwargs):
        calls.append(query)
        return [dict(item) for item in (narrow if len(calls) <= 4 else wider)]

    cleanup: list = []
    patch_tools(cleanup, search_news=fake_search, score_relevance=lambda article: (10, []))
    try:
        state = run_graph(offline_settings(output_dir))
    finally:
        for undo in cleanup:
            undo()

    assert len(calls) > 4, "the widening pass never ran"
    assert len(state["articles"]) == 5, len(state["articles"])
    kept_urls = {article["url"] for article in state["articles"]}
    assert {hit["url"] for hit in narrow} <= kept_urls, "widening dropped a story it had kept"


def test_a_revision_that_drops_stories_is_repaired(output_dir: Path) -> None:
    """A model told to fix one item sometimes deletes it. The issue keeps it.

    Without this, the loop rejects the revision, re-reviews the same draft and
    delivers a failing issue after burning its revision budget.
    """
    from newsletter_agent.llm import MockLLM

    class _DeletingLLM(MockLLM):
        def revise_newsletter(self, goal, draft, critique, *, notes=""):
            thinner = dict(draft)
            thinner["items"] = draft["items"][:2]
            return thinner

    cleanup: list = []
    patch_tools(
        cleanup,
        search_news=lambda *a, **k: fixture_hits(10),
        score_relevance=lambda article: (10, []),
    )
    try:
        state = run_graph(offline_settings(output_dir), llm=_DeletingLLM())
    finally:
        for undo in cleanup:
            undo()

    assert any("lost stories" in entry["message"] for entry in state["trace"]), (
        "the rejected revision should say what happened"
    )
    assert len(state["draft"]["items"]) == 7, "every story should survive the repair"
    assert state["critique"]["verdict"] == "ready", state["critique"]["issues"]
    assert state["final"]["review_status"] == "passed"
    assert "7 stories" in state["draft"]["subject"]


def test_a_short_draft_is_topped_up_from_the_pool(output_dir: Path) -> None:
    """The first live run came back with four items when five were available.

    Which stories to include is the model's call. How many is the brief's, so the
    graph writes the missing one in from the pool research already prepared.
    """
    from newsletter_agent.llm import MockLLM

    class _ShyLLM(MockLLM):
        def write_newsletter(self, goal, plan, articles, *, pool_size=None):
            draft = super().write_newsletter(goal, plan, articles, pool_size=pool_size)
            draft["items"] = draft["items"][:4]
            return draft

    state = run_graph(offline_settings(output_dir), llm=_ShyLLM())

    assert len(state["draft"]["items"]) == 5, len(state["draft"]["items"])
    assert any("Added 1 story the writer left out" in entry["message"] for entry in state["trace"])
    assert state["final"]["review_status"] == "passed"
    assert state["revisions"] == 0, "the count should be fixed without spending a revision"


def test_a_short_issue_is_sent_back_even_when_the_model_says_ready(output_dir: Path) -> None:
    """The first live Gemini run delivered four items and called them ready.

    Reading well and meeting the brief are different questions, so the count is
    checked in the graph rather than left to the critic's judgment.
    """
    from newsletter_agent.llm import MockLLM

    class _LenientLLM(MockLLM):
        def write_newsletter(self, goal, plan, articles, *, pool_size=None):
            self.pool = list(articles)
            draft = super().write_newsletter(goal, plan, articles, pool_size=pool_size)
            draft["items"] = draft["items"][:4]
            return draft

        def fill_items(self, goal, articles):
            return []  # so the count check is the only thing left to catch it

        def critique_newsletter(self, goal, draft, *, min_score, pool_size):
            return {"score": 9, "verdict": "ready", "strengths": ["reads well"],
                    "issues": [], "suggestions": []}

        def revise_newsletter(self, goal, draft, critique, *, notes=""):
            used = {item["url"] for item in draft["items"]}
            spare = next((a for a in self.pool if a["url"] not in used), None)
            assert spare is not None, "the pool had nothing left to add"
            fixed = dict(draft)
            fixed["items"] = list(draft["items"]) + [
                {
                    "title": spare["title"],
                    "url": spare["url"],
                    "source": spare["source"],
                    "summary": "The story the draft left out, written up so it stands "
                    "on its own for a reader who has not seen it.",
                    "why_it_matters": "It closes the gap the editor flagged.",
                }
            ]
            return fixed

    state = run_graph(offline_settings(output_dir), llm=_LenientLLM())

    assert state["critiques"][0]["verdict"] == "revise", "a four item issue should not pass"
    assert any("items" in issue for issue in state["critiques"][0]["issues"])
    assert len(state["final"]["item_count"] if False else state["draft"]["items"]) == 5
    assert state["final"]["review_status"] == "passed"


def test_off_topic_and_promotional_stories_are_dropped(output_dir: Path) -> None:
    run = run_newsletter_agent(GOAL, settings=offline_settings(output_dir))

    titles = [item["title"].lower() for item in run.draft["items"]]
    urls = [item["url"].lower() for item in run.draft["items"]]
    assert not any("401(k)" in title or "marriage" in title for title in titles), (
        "a story from another section of the paper got through"
    )
    assert not any("/press-release/" in url for url in urls), "a press release got through"
    assert run.articles, "everything was filtered out, the rules are too strict"
    assert all(article["relevance"] >= 2 for article in run.articles)
    assert any("Dropped" in entry["message"] for entry in run.trace), (
        "the trace should say why a story was dropped"
    )


def test_human_in_the_loop_stops_before_delivery(output_dir: Path) -> None:
    run = run_newsletter_agent(GOAL, mode="hitl", settings=offline_settings(output_dir))

    assert run.needs_review, "hitl mode should pause before delivering"
    assert run.final == {}, "nothing should be delivered before the human decides"
    assert run.review_request is not None
    assert run.review_request["draft"]["subject"] == run.draft["subject"]

    finished = run.resume({"action": "approve"})
    assert finished.status == "finished"
    assert Path(finished.final["html_path"]).exists()


def test_human_in_the_loop_can_request_a_revision(output_dir: Path) -> None:
    decisions = [{"action": "revise", "notes": "shorter intro please"}, {"action": "approve"}]
    subjects = []

    def handler(payload: dict) -> dict:
        subjects.append(payload["draft"]["subject"])
        return decisions.pop(0)

    run = run_newsletter_agent(
        GOAL,
        mode="hitl",
        settings=offline_settings(output_dir),
        review_handler=handler,
    )

    assert run.status == "finished", run.error
    assert len(subjects) == 2, "the reviewer should have seen the draft twice"
    assert any("Reviewer asked for changes" in entry["message"] for entry in run.trace)


def test_autonomous_mode_never_pauses(output_dir: Path) -> None:
    asked = []
    run = run_newsletter_agent(
        GOAL,
        settings=offline_settings(output_dir),
        review_handler=lambda payload: asked.append(payload) or {"action": "approve"},
    )
    assert run.status == "finished"
    assert asked == [], "autonomous mode must not call the review handler"


def test_the_cli_runs_human_in_the_loop(output_dir: Path) -> None:
    """The toggle from the command line: pause, approve, deliver."""
    env = dict(os.environ)
    env.pop("GEMINI_API_KEY", None)
    env.update(
        NEWSLETTER_PROVIDER="mock",
        NEWSLETTER_OFFLINE="1",
        NEWSLETTER_OUTPUT_DIR=str(output_dir),
    )
    result = subprocess.run(
        [sys.executable, "run.py", "--mode", "hitl", "--offline", "--provider", "mock",
         "--out", str(output_dir)],
        cwd=PROJECT_ROOT,
        input="a\n",
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "HUMAN REVIEW" in result.stdout, "the review prompt never appeared"
    assert "SIMULATED SEND" in result.stdout
    assert "subscribers@example.com (simulated, nothing was sent)" in result.stdout
    assert list(Path(output_dir).glob("newsletter_*.html"))


def test_the_streamlit_front_end_runs(output_dir: Path) -> None:
    """The front end builds, takes the goal, and runs the agent when clicked."""
    from streamlit.testing.v1 import AppTest

    saved = os.environ.get("NEWSLETTER_OUTPUT_DIR")
    os.environ["NEWSLETTER_OUTPUT_DIR"] = str(output_dir)
    os.environ["NEWSLETTER_PROVIDER"] = "mock"
    try:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
        at.run()
        assert not at.exception, at.exception
        assert at.text_area[0].value == GOAL, "the goal box should open with the brief's goal"

        at.text_area[0].set_value(GOAL)
        at.checkbox[0].check()  # offline, so the page test touches no network
        at.button[0].click().run()
        assert not at.exception, at.exception
    finally:
        if saved is None:
            os.environ.pop("NEWSLETTER_OUTPUT_DIR", None)
        else:
            os.environ["NEWSLETTER_OUTPUT_DIR"] = saved

    assert list(Path(output_dir).glob("newsletter_*.html")), "the page never produced a newsletter"


class _StubResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _StubModels:
    """Answers like Gemini would, without a network call.

    The writer's reply is built from the source list in the prompt, the way a
    well behaved model copies it. Subclasses can misbehave instead.
    """

    invent_links = False

    def generate_content(self, *, model, contents, config=None):
        prompt = contents if isinstance(contents, str) else str(contents)
        if "Plan the research" in prompt:
            return _StubResponse(
                '{"queries": ["ai agents"], "audience": "builders", "tone": "plain",'
                ' "sections": ["This week"], "notes": "keep it short"}'
            )
        if "Review it as an editor" in prompt:
            return _StubResponse(
                '```json\n{"score": 9, "verdict": "ready", "strengths": ["clear"],'
                ' "issues": [], "suggestions": []}\n```'
            )
        return _StubResponse(json.dumps(self._issue(prompt)))

    def _issue(self, prompt: str) -> dict:
        items = self._items_from(prompt)
        if self.invent_links:
            for item in items:
                slug = "-".join(item["title"].lower().split()[:6])
                item["url"] = "https://example.com/" + slug
                item["source"] = "example.com"
        return {
            "subject": "Agents this week",
            "preheader": "Three things worth your time.",
            "intro": "A short issue about the parts of agent work that changed this "
            "week, and why they matter to anyone shipping one.",
            "items": items,
            "closing": "That is the issue.",
        }

    @staticmethod
    def _items_from(prompt: str) -> list[dict]:
        """Read the source list back out of the prompt, as a writer would."""
        found = re.findall(
            r"\[\d+\] title: (.*?)\n\s+url: (.*?)\n\s+source: (.*?)\n", prompt
        )
        return [
            {
                "title": title.strip(),
                "url": url.strip(),
                "source": source.strip(),
                "summary": "Enough detail that the story stands on its own for a "
                "reader who has not seen it yet.",
                "why_it_matters": "It changes what a single agent can be trusted with.",
            }
            for title, url, source in found
        ][:5]


class _LinkInventingModels(_StubModels):
    """Right headlines, made-up links: the failure that shipped once."""

    invent_links = True


def test_a_link_the_writer_invented_is_repaired(output_dir: Path) -> None:
    """A made-up URL never reaches the newsletter.

    The writer is told to copy links from the source list. When it invents a
    placeholder instead, the item is matched back to its real source by
    headline, so a reader clicking through lands on the story rather than on a
    dead domain.
    """
    from newsletter_agent.llm import GeminiLLM

    llm = GeminiLLM(api_key="test-key", model="gemini-test")
    llm._client = type("StubClient", (), {"models": _LinkInventingModels()})()

    state = run_graph(offline_settings(output_dir), llm=llm)

    pool_urls = {article["url"] for article in state["articles"]}
    assert state["draft"]["items"], "every item was dropped instead of repaired"
    for item in state["draft"]["items"]:
        assert item["url"] in pool_urls, "an invented link survived: %s" % item["url"]
        assert "example.com" not in item["url"]
    assert any("Repaired" in entry["message"] for entry in state["trace"]), (
        "the repair was silent"
    )


def test_the_gemini_path_parses_and_validates_model_output(output_dir: Path) -> None:
    """The Gemini provider's plumbing, with the network replaced by a stub.

    This does not prove the live API works. It proves that what the API returns
    is parsed, validated and routed correctly, which is the part of that path
    that can be tested without a key.
    """
    from newsletter_agent.llm import GeminiLLM

    llm = GeminiLLM(api_key="test-key", model="gemini-test")
    llm._client = type("StubClient", (), {"models": _StubModels()})()

    state = run_graph(offline_settings(output_dir), llm=llm)

    assert state["plan"]["queries"] == ["ai agents"]
    assert state["draft"]["subject"] == "Agents this week"
    assert state["draft"]["items"], "the writer returned no items"
    assert len(state["draft"]["items"]) == len(state["articles"]), (
        "the issue should use every story research kept, and invent none"
    )
    pool_urls = {article["url"] for article in state["articles"]}
    for item in state["draft"]["items"]:
        assert item["url"] in pool_urls
    assert state["critique"]["verdict"] == "ready", "a fenced JSON reply should still parse"
    assert state["final"]["subject"] == "Agents this week"


def test_the_graph_is_pure_langgraph(output_dir: Path) -> None:
    """LangGraph, not LangChain: no langchain import anywhere in the package."""
    from newsletter_agent.graph import build_graph
    from newsletter_agent.llm import MockLLM

    graph = build_graph(offline_settings(output_dir), MockLLM())
    assert type(graph).__name__ == "CompiledStateGraph"

    for path in (PROJECT_ROOT / "newsletter_agent").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "from langchain" not in source, path.name
        assert "import langchain" not in source, path.name


def test_bad_input_is_rejected_early(output_dir: Path) -> None:
    for bad_goal in ("", "   "):
        try:
            run_newsletter_agent(bad_goal, settings=offline_settings(output_dir))
        except ValueError:
            continue
        raise AssertionError("an empty goal should raise ValueError")

    try:
        run_newsletter_agent(GOAL, mode="sideways", settings=offline_settings(output_dir))
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown mode should raise ValueError")


def json_fixtures() -> list[dict]:
    """The bundled snapshot, read straight from the file."""
    import json

    path = PROJECT_ROOT / "newsletter_agent" / "fixtures" / "articles.json"
    return json.loads(path.read_text(encoding="utf-8"))


TESTS = [
    test_one_call_runs_the_whole_job,
    test_the_goal_is_used_as_given,
    test_the_stages_run_in_order,
    test_planning_produces_a_research_plan,
    test_research_reads_two_public_sources,
    test_the_issue_has_five_to_seven_items,
    test_every_item_has_a_link_a_summary_and_a_reason,
    test_the_newsletter_is_written_as_markdown_and_html,
    test_the_send_is_simulated,
    test_the_tools_are_wired_into_the_run,
    test_self_critique_improves_the_draft,
    test_the_revision_loop_runs_inside_the_pipeline,
    test_a_thin_pool_still_passes_review,
    test_widening_never_shrinks_the_pool,
    test_a_revision_that_drops_stories_is_repaired,
    test_a_short_draft_is_topped_up_from_the_pool,
    test_a_short_issue_is_sent_back_even_when_the_model_says_ready,
    test_off_topic_and_promotional_stories_are_dropped,
    test_human_in_the_loop_stops_before_delivery,
    test_human_in_the_loop_can_request_a_revision,
    test_autonomous_mode_never_pauses,
    test_the_cli_runs_human_in_the_loop,
    test_the_streamlit_front_end_runs,
    test_a_link_the_writer_invented_is_repaired,
    test_the_gemini_path_parses_and_validates_model_output,
    test_the_graph_is_pure_langgraph,
    test_bad_input_is_rejected_early,
]


def main() -> int:
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        for test in TESTS:
            output_dir = Path(tmp) / test.__name__
            output_dir.mkdir()
            try:
                test(output_dir)
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {test.__name__}\n      {exc}", flush=True)
            except Exception:
                failures += 1
                print(f"ERROR {test.__name__}")
                traceback.print_exc()
            else:
                print(f"ok    {test.__name__}", flush=True)

    print(f"\n{len(TESTS) - failures}/{len(TESTS)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
