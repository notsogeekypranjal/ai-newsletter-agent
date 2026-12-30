# Newsletter agent

A small agent that takes one plain-English goal and produces a finished weekly
newsletter: it plans its own research, searches and reads articles, writes a
draft, reviews that draft, revises it, and writes Markdown and HTML to disk.

I wrote it in pure LangGraph. There is no LangChain in the dependency tree, and
no API key is needed to run it.

```bash
python run.py
```

```
> [plan] Planned 4 searches: latest AI agent news; AI agent framework release; ...
> [research] 8 results for 'latest AI agent news'
> [research] Read 'AI Agents Would Need "Something Like 40x" More CPUs' (3963 characters)
> [research] Dropped 'My husband built an AI agent that changed our marriage' (about agent; off topic: marriage)
> [research] Dropped 'Coupa Announces Latest Product Release Featuring AI Agents' (promotional: announces)
> [research] Keeping 5 articles to write from
> [write] Drafted 5 items, subject 'Latest AI agent news: 5 stories this week'
> [critique] Review 1: 10/10, ready (0 issues)
> [deliver] Saved newsletter_2026-12-29_203638.md and newsletter_2026-12-29_203638.html
```

## Running it

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run.py                      # writes output/newsletter_*.md and .html
python -m streamlit run app.py     # the front end
```

Run the page with `python -m streamlit`, not bare `streamlit`. On Windows the
`Scripts` folder that holds the `streamlit` command is often not on `PATH`, and
the module form works wherever `python` does.

With no `GEMINI_API_KEY`, the pipeline runs in mock mode: same graph, same
tools, same files, with a deterministic local writer instead of model calls. I
did that so a reviewer can clone the repo, run one command, and see the whole
thing work before deciding whether to bother with a key.

| Command | Model | What runs |
| --- | --- | --- |
| `python run.py` | mock | full pipeline, deterministic writer, live web search |
| `python run.py --offline` | mock | full pipeline against the bundled snapshot, no network at all |
| `python run.py --provider gemini` | Gemini | full pipeline with real model calls |
| `python run.py --mode hitl` | either | same pipeline, stops before delivery and waits for you |

To use the real model, put the key in `.env`:

```bash
echo "GEMINI_API_KEY=your-key-here" >> .env
python run.py
```

`NEWSLETTER_PROVIDER` is empty by default, which means "use Gemini if there is a
key, mock otherwise". The key is read from `.env`, which is gitignored; only
`.env.example` is committed. A free key comes from
<https://aistudio.google.com/app/apikey>. The default model is
`gemini-2.5-flash` and `GEMINI_MODEL` changes it.

## What one run does

The goal is the one in the brief: *"Create a weekly newsletter on latest AI
agent news and send it to our subscribers."*

The agent plans first. It turns the goal into three or four search queries, names
an audience and a tone, and writes itself a note about what to look for. I wanted
the plan visible in the trace rather than buried in a prompt, because the plan is
where a run usually goes wrong.

Then it researches. Every query goes to Bing News and Hacker News, results are
merged, deduplicated by URL and title, and anything older than the lookback window
is dropped. Each article is downloaded and summarised locally, then scored for
relevance and thrown out if it does not belong. A page that will not load falls
back to the search snippet.

Then it writes, reviews its own draft against a checklist, and revises if the
review says to. Two revisions maximum, so a stubborn model cannot loop. Finally
it renders Markdown and HTML, saves both to `output/`, and prints the subject and
the plain-text email. The send is simulated.

```
goal
  |
  v
plan --> research --> write --> critique --+--> revise --> critique
                                     |                        |
                                     | (ready, or out of budget)
                                     v                        |
                             human_review (hitl only)         |
                                     |                        |
                                     v                        |
                                 deliver <--------------------+
```

Each node is a function that reads the state and returns only the keys it
changed. The state is a TypedDict in `newsletter_agent/state.py`, so the contract
between nodes is written down in one place and every step can be tested alone.

## How stories are chosen

A search for "AI agents" returns a 401(k) story with the word "agent" in it and a
pile of vendor press releases. Both would embarrass a real newsletter. I could
have told the model "only include relevant stories" and hoped, but that works
until it does not and you find out from a reader. So selection is a rule set in
`tools.score_relevance`:

- mentions of agents, agentic, tool calling, MCP, orchestration, guardrails,
  autonomy and evals score; a mention in the title counts double
- retirement, marriage, mortgages, celebrity and sport score minus six, however
  often the word "agent" appears
- press-release wording, wire service names, `/press-release/` URLs and
  announcement verbs like "announces" and "unveils" score minus five. Reporting
  uses "said" and "told"; marketing uses the others
- two titles whose significant words overlap by more than half are the same
  announcement, so only the stronger one stays

Every drop is printed with its reason. The thresholds are settings
(`min_relevance`, the overlap in `dedupe_stories`), not magic numbers inside a
prompt.

## Design decisions

**LangGraph, because the pipeline really loops.** Write, review and revise is a
cycle, and human review is a pause that has to survive a page reload. LangGraph
models both directly with nodes, conditional edges and `interrupt()`. LangChain
would have added a layer over prompt and tool plumbing I did not need, and it
would have hidden the control flow, which is the part of this exercise worth
reading.

**A link is checked before it is published.** The writer is told to copy URLs
from the source list and mostly does. When it does not, it invents a placeholder
that looks like a URL, and a reader who clicks it lands on a dead domain. No
prompt rule catches that reliably, so `_repair_links` runs between drafting and
review: every item is matched back to a source article by headline, the real URL
and publisher are restored, and an item with no matching source is dropped
instead of published. A shorter issue is better than a broken one, and the drop
is printed with its reason like every other one.

**The tools are plain functions, not model-selected tools.** The sequence of steps
is known before the run starts, so the model never has to decide which tool to
call. Its job is judgment: which queries to run, how to write the issue, what is
wrong with the draft. Routing belongs to the graph. Keeping the tools as functions
means every call appears in the trace with its arguments, and a broken tool can be
tested without a model. Wiring them into Gemini function calling would be a small
change if the agent ever needed to choose.

**Summarising happens locally.** Reading ten articles through a model would cost
more than writing the newsletter and would make runs non-repeatable. Extractive
summarising is good enough to feed the writer, and it means research works with no
key at all.

**The critique returns a verdict and a list of issues, not a score.** A number
tells you the draft is bad; it does not tell you what to change. The reviser needs
the issues and the suggested fix. The router only accepts "ready" or "out of
revisions", so a model that keeps scoring six cannot loop forever.

**A revision has to be better, not just different.** My first version rejected any
revision with fewer items, which also rejected the correct fix: eight items down
to seven is exactly what the critique asked for. Now a revision may trim down to
five, and below that the graph keeps every story and takes the rewrites that did
arrive. Without that, the loop could make the issue thinner every round, or
reject a good revision and deliver the failing draft it started with.

**The item count is checked in code.** On the first live Gemini run the model
wrote four items, the pool had five, and the critic called the draft ready because
it read well. Reading well and meeting the brief are different questions. The
graph checks the count itself now and sends a short issue back for a revision.

**Human-in-the-loop uses `interrupt()` and a checkpointer.** The node calls
`interrupt(draft)`, LangGraph saves the state there, the caller gets the draft
back, and `Command(resume=decision)` continues at the same node. A callback inside
the node would block the graph and could not survive a web request. With the
checkpointer, the Streamlit page can show the draft, take a click, and resume the
same run.

**Mock mode is a real code path, not a stub.** It implements the same four methods
as the Gemini class, so the graph, the tools, the loop, the interrupt and the
delivery all run for real. That is what the test suite runs against, and it is why
the app works on a machine with no key. Its writer deliberately keeps up to eight
items so the critique has something real to catch.

**Relevance is a filter, not a hope.** Scoring stories with rules means the
behaviour is the same on every run, the reasons appear in the trace, and there is
a test that a 401(k) story and a press release cannot reach the newsletter.

**The mock writer cleans its own prose.** Extractive summarising scrapes captions,
pull quotes and cookie notices along with the article. Before a sentence is
allowed into a summary it needs a verb, closed quotes, and fewer than 55%
capitalised words, which is what removes bylines and captions. What is left reads
like writing rather than scraping, and mock mode is what a reviewer sees first.

**Errors are handled where they happen.** The two search sources fail
independently, so one outage does not end a run. A paywalled article falls back to
the search snippet. The model layer validates every response, retries once if the
JSON will not parse, and retries the call itself when the API answers 503 or 429.
A run that cannot continue returns a message saying what to try, not a
half-written issue.

**The work is bounded.** At most four queries, sixteen candidate articles, two
revisions and two human rounds. A run cannot wander.

## Project layout

```
ai-newsletter-agent/
├── run.py                     command line entry point
├── app.py                     Streamlit front end
├── newsletter_agent/
│   ├── __init__.py            exports run_newsletter_agent
│   ├── agent.py               the entry function and the run object
│   ├── graph.py               the LangGraph pipeline and its routing
│   ├── state.py               the TypedDicts that flow between nodes
│   ├── tools.py               search, read, summarise, render
│   ├── llm.py                 Gemini and mock implementations of one interface
│   ├── prompts.py             every prompt, in one file
│   ├── config.py              settings from .env
│   └── fixtures/articles.json frozen article snapshot for offline runs
├── scripts/capture_fixtures.py refresh that snapshot from the live web
├── tests/test_pipeline.py     one test per requirement, no key, no network
├── samples/                   two example issues
├── requirements.txt
├── .env.example
└── .gitignore
```

## Tests

```bash
python tests/test_pipeline.py
```

Twenty-seven checks, offline, under two minutes including the Streamlit page
test. There is one test per thing the brief asks for, so the suite fails when a
requirement breaks rather than when a helper changes shape. The ones worth
naming: a full run produces five to seven items and writes both files; off-topic
stories and press releases are dropped and nothing below the threshold reaches
the newsletter; a draft over the limit is revised until it passes and the score
goes up; a thin week of three stories passes review instead of looping forever;
a revision that deletes stories is repaired instead of delivered; a four-item
draft is sent back even when the critic calls it ready; an invented link is
matched back to its real source before it can reach a reader; human-in-the-loop stops
before delivery, resumes on approval, and can ask for one revision first; the
CLI runs the human-in-the-loop path end to end; the Streamlit page builds, takes
the goal and produces a newsletter; and the Gemini provider's parsing, validation
and fence stripping work with the API call stubbed out.

The Gemini test stubs the client, so it proves what the API returns is parsed and
routed correctly. It does not prove the live API works. That needs a key, and it
is the run I did by hand.

## Samples

`samples/sample_newsletter.md` and `.html` are one run in mock mode against the
bundled snapshot. Five stories survived the relevance filter; the 401(k) story,
the marriage story and three press releases did not. The prose is extractive,
which is what mock mode is: a way to see the pipeline work without a key.

`samples/sample_newsletter_gemini.md` and `.html` are the same snapshot through
the real model, so the comparison is fair. The model wrote the subject, the intro,
the summaries and the why-it-matters lines. The difference between the two files
is the difference between extractive and written prose.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | unset | enables the Gemini provider |
| `GEMINI_MODEL` | `gemini-2.5-flash` | model name |
| `NEWSLETTER_PROVIDER` | auto | `gemini`, `mock`, or empty to pick from the key |
| `NEWSLETTER_OFFLINE` | `0` | `1` reads the bundled snapshot instead of the web |
| `NEWSLETTER_OUTPUT_DIR` | `./output` | where newsletters are written |

## Calling it from code

```python
from newsletter_agent import run_newsletter_agent

run = run_newsletter_agent("Create a weekly newsletter on latest AI agent news")
print(run.subject, len(run.draft["items"]))
```

Human-in-the-loop needs one more step by definition, so it has two shapes:

```python
# with a callback: still one call, the callback answers the review
run_newsletter_agent(goal, mode="hitl", review_handler=ask_the_user)

# without one: the call returns as soon as the agent needs a decision
run = run_newsletter_agent(goal, mode="hitl")
if run.needs_review:
    print(run.review_request["draft"]["subject"])
    run = run.resume({"action": "approve"})
    # or: run.resume({"action": "revise", "notes": "shorter intro"})
```

The terminal uses the first shape. The Streamlit app uses the second, because a
web page cannot block on `input()` the way a terminal can.
