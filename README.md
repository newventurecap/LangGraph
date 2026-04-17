# LangGraph Boardroom Debate Simulator

An autonomous AI boardroom debate system built with LangGraph. Given a strategic topic, two AI agents — a **Strategist** and a **Risk Auditor** — argue opposing positions through structured rounds, and a neutral executive produces a final verdict and strategy report.

---

## What it does

- Takes any strategic business topic as input (e.g. "Should we replace our customer support team with AI agents?")
- Runs a multi-round structured debate between a Strategist (pro) and a Risk Auditor (con)
- Persists debate state using SQLite checkpoints for crash recovery and resumability
- Produces a written **Strategy Report** with argument history, conflict summary, and executive verdict
- Maintains a debate index (`index.md`) across runs

---

## How it works

```
input_topic.txt
      │
      ▼
boardroom_debate.py  ← LangGraph state machine
      │
      ├── Strategist agent   (pro arguments, revisions)
      ├── Risk Auditor agent (con arguments, risk flags)
      └── Executive node     (verdict + final report)
      │
      ▼
strategy_report_<topic>.md  +  index.md
```

State is checkpointed to `debate_checkpoints.sqlite` after every node, so debates can be paused and resumed.

---

## Project layout

```
LangGraph/
├── boardroom_debate.py       # main LangGraph graph definition and runner
├── input_topic.txt           # set your debate topic here
├── run_topic_check.sh        # helper to validate topic input
├── requirements.txt          # Python dependencies
├── debate_checkpoints.sqlite # persistent state checkpoints
├── debate_log.txt            # raw debate log output
└── strategy_report_*.md      # generated strategy reports per topic
```

---

## Quick start

**Prerequisites:** Python 3.10+, OpenAI API key

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your OpenAI API key
export OPENAI_API_KEY=sk-...

# 3. Set your debate topic
echo "Should we expand into the European market next quarter?" > input_topic.txt

# 4. Run the debate
python boardroom_debate.py
```

The generated strategy report will appear as `strategy_report_<topic>.md` and be indexed in `index.md`.

---

## Dependencies

| Package | Purpose |
|---|---|
| `langgraph` | Agent graph orchestration |
| `langgraph-checkpoint-sqlite` | Persistent state checkpointing |
| `openai` | LLM calls |
| `python-dotenv` | Environment variable loading |

---

## Output format

Each strategy report contains:
- **Topic** — the input question
- **Pro Argument History** — Strategist's positions across revisions
- **Con Argument History** — Risk Auditor's objections across revisions
- **Conflict Summary** — neutral synthesis of both positions
- **Executive Verdict** — final recommendation with rationale
- **Token usage** — estimated total tokens consumed
