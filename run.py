"""Command line entry point.

    python run.py                          # the goal from the brief, mock mode
    python run.py --mode hitl              # pause for your approval before sending
    python run.py --offline                # no network, bundled article snapshot
    python run.py --provider gemini        # needs GEMINI_API_KEY in .env
"""

from __future__ import annotations

import argparse
import sys

from newsletter_agent import Settings, run_newsletter_agent

DEFAULT_GOAL = (
    "Create a weekly newsletter on latest AI agent news and send it to our subscribers."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the AI newsletter agent once.")
    parser.add_argument("--goal", default=DEFAULT_GOAL, help="What the newsletter should cover.")
    parser.add_argument("--mode", choices=["autonomous", "hitl"], default="autonomous")
    parser.add_argument("--provider", choices=["auto", "gemini", "mock"], default="auto")
    parser.add_argument("--offline", action="store_true", help="Use the bundled snapshot, no network.")
    parser.add_argument("--max-revisions", type=int, default=None, help="How many self-revisions to allow.")
    parser.add_argument("--out", default=None, help="Directory for the generated newsletter.")
    args = parser.parse_args(argv)

    try:
        settings = Settings.from_env(
            provider=None if args.provider == "auto" else args.provider,
            offline=args.offline or None,
            max_revisions=args.max_revisions,
            output_dir=args.out,
        )
    except ValueError as exc:
        print(f"Configuration problem: {exc}", file=sys.stderr)
        return 2

    print(f"Model:   {settings.provider}" + (" (no key needed)" if settings.using_mock else f" / {settings.model}"))
    print(f"Offline: {settings.offline}")
    print(f"Mode:    {args.mode}")
    print(f"Goal:    {args.goal}")
    print("-" * 72)

    run = run_newsletter_agent(
        args.goal,
        mode=args.mode,
        settings=settings,
        review_handler=console_review if args.mode == "hitl" else None,
        on_step=print_step,
    )

    if run.status == "failed":
        print(f"\nRun failed: {run.error}", file=sys.stderr)
        return 1

    if run.needs_review:  # only reachable without a review handler
        print("\nPaused for review. Call run.resume({...}) to continue.")

    print_final(run)
    return 0


def print_step(entry: dict) -> None:
    marker = "!" if entry.get("level") == "warning" else ">"
    print(f"  {marker} [{entry['step']}] {entry['message']}")


def console_review(payload: dict) -> dict:
    """The human half of human-in-the-loop mode, on the terminal."""
    draft = payload.get("draft", {})
    critique = payload.get("critique", {})

    print("\n" + "=" * 72)
    print("HUMAN REVIEW")
    print("=" * 72)
    print(f"Subject: {draft.get('subject', '')}")
    print(f"Items:   {len(draft.get('items', []))}")
    for number, item in enumerate(draft.get("items", []), start=1):
        print(f"  {number}. {item.get('title', '')} ({item.get('source', '')})")
    print(f"Critique: {critique.get('score', 0)}/10, {critique.get('verdict', '')}")
    for issue in critique.get("issues", []):
        print(f"  - {issue}")

    while True:
        answer = input("\n[a]pprove and send   [r]evise with notes   [q]uit: ").strip().lower()
        if answer.startswith("a"):
            return {"action": "approve"}
        if answer.startswith("r"):
            notes = input("Notes for the revision: ").strip()
            return {"action": "revise", "notes": notes}
        if answer.startswith("q"):
            raise SystemExit("Stopped before sending. Nothing was delivered.")


def print_final(run) -> None:
    final = run.final
    if not final:
        print("\nNo newsletter was produced.")
        return

    print("\n" + "=" * 72)
    print("SIMULATED SEND")
    print("=" * 72)
    print("To:      subscribers@example.com (simulated, nothing was sent)")
    print(f"Subject: {final['subject']}")
    print("-" * 72)
    print(final["plain"])

    print("-" * 72)
    print(f"Items:     {final['item_count']}")
    print(f"Revisions: {run.revisions}")
    for record in run.critiques:
        print(f"  review {record['round']}: {record['score']}/10 {record['verdict']}")
    print(f"Markdown:  {final['markdown_path']}")
    print(f"HTML:      {final['html_path']}")


if __name__ == "__main__":
    raise SystemExit(main())
