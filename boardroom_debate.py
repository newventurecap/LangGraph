"""Boardroom debate workflow with durable checkpoints and smart auto resume.

Primary command:
  LangGraph/.venv/bin/python LangGraph/boardroom_debate.py

Typical flow:
- First run starts a new debate and pauses before the final judge turn.
- Second run resumes automatically, completes the debate, and exports markdown.

Generated artifacts:
- LangGraph/graph_structure.png
- LangGraph/strategy_report_<topic_slug>.md
- LangGraph/debate_log.txt
- LangGraph/index.md
"""

import hashlib
import os
import re
import sqlite3
import sys
from math import ceil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from openai import OpenAI

load_dotenv()

MODEL_NAME = "gpt-4o-mini"
SUMMARY_MODEL_NAME = "gpt-4o-mini"
INPUT_TOPIC_PATH = Path(__file__).resolve().parent / "input_topic.txt"
DEBATE_LOG_PATH = Path(__file__).resolve().parent / "debate_log.txt"
INDEX_PATH = Path(__file__).resolve().parent / "index.md"
SEMANTIC_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
}

STAGE_HEADERS = {
    "strategist_node": "--- 🚀 STRATEGIST IS DRAFTING ---",
    "risk_officer_node": "--- 🕵️ RISK OFFICER IS REVIEWING ---",
    "judge_node": "--- ⚖️ JUDGE IS DECIDING ---",
    "summarize_node": "--- 🧾 SUMMARIZER IS CONDENSING ---",
    "archivist_node": "--- 🗂️ ARCHIVIST IS INDEXING ---",
}


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to .env before running.")
    return OpenAI(api_key=api_key)


def ask_llm(system_prompt: str, user_prompt: str, model_name: str = MODEL_NAME) -> str:
    try:
        client = get_openai_client()
        response = client.responses.create(
            model=model_name,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
        )
        return response.output_text.strip()
    except Exception as exc:
        raise RuntimeError(
            "LLM request failed. Verify OPENAI_API_KEY and network access, then rerun "
            "the same command to continue from the saved checkpoint."
        ) from exc


class BoardroomState(TypedDict):
    topic: str
    pro_argument: str
    con_argument: str
    pro_history: list[str]
    con_history: list[str]
    final_report: str
    revision_count: int
    feedback: str
    running_summary: str
    estimated_total_tokens: int
    thread_id: NotRequired[str]
    report_path: NotRequired[str]
    archivist_summary: NotRequired[str]


def estimate_tokens_from_text(*chunks: str) -> int:
    total_words = sum(len(chunk.split()) for chunk in chunks if chunk)
    return ceil(total_words * 1.3)


def slugify_topic(topic: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", (topic or "").strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "untitled_topic"


def normalize_topic_for_semantics(topic: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9\s]+", " ", (topic or "").lower())
    tokens = [token for token in clean.split() if token and token not in SEMANTIC_STOPWORDS]
    return sorted(set(tokens))


def semantic_id_for_topic(topic: str, length: int = 12) -> str:
    normalized_tokens = normalize_topic_for_semantics(topic)
    semantic_base = " ".join(normalized_tokens)
    digest = hashlib.sha256(semantic_base.encode("utf-8")).hexdigest()
    return digest[:length]


def thread_id_for_new_session(topic: str, semantic_id: str) -> str:
    topic_slug = slugify_topic(topic)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"debate_{semantic_id}_{topic_slug}_{run_id}"


def extract_topic_slug_from_thread_id(thread_id: str) -> str:
    if not thread_id.startswith("debate_"):
        return slugify_topic(thread_id)

    payload = thread_id[len("debate_") :]
    parts = payload.split("_")
    if len(parts) >= 3 and re.fullmatch(r"[0-9a-f]{12}", parts[0]):
        slug, _, _ = payload[len(parts[0]) + 1 :].rpartition("_")
        if slug:
            return slug
    return payload


def _humanize_slug(slug: str) -> str:
    return re.sub(r"_+", " ", slug.strip("_")).strip() or "untitled topic"


def find_existing_threads_for_semantic_id(
    checkpoint_path: Path,
    semantic_id: str,
    topic_slug: str,
) -> list[str]:
    if not checkpoint_path.exists():
        return []

    query = (
        "SELECT thread_id, MAX(rowid) AS latest_row "
        "FROM checkpoints "
        "WHERE thread_id LIKE ? OR thread_id = ? "
        "GROUP BY thread_id "
        "ORDER BY latest_row DESC"
    )
    rows: list[tuple[str, int]] = []

    with sqlite3.connect(checkpoint_path) as conn:
        cursor = conn.cursor()
        try:
            cursor.execute(query, (f"debate_{semantic_id}_%", f"debate_{topic_slug}"))
            rows = cursor.fetchall()
        except sqlite3.Error:
            return []

    return [thread_id for thread_id, _ in rows if thread_id]


def load_topic_from_file() -> str:
    if not INPUT_TOPIC_PATH.exists():
        raise RuntimeError(f"Topic input file missing: {INPUT_TOPIC_PATH}")

    lines = INPUT_TOPIC_PATH.read_text(encoding="utf-8").splitlines()
    for line in lines:
        topic = line.strip()
        if topic:
            return topic

    raise RuntimeError(f"Topic input file is empty: {INPUT_TOPIC_PATH}")


def write_log_entry(topic: str, thread_id: str, node_name: str, content: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sanitized_content = (content or "").strip()
    entry_lines = [
        "====================",
        f"[{timestamp}] - [thread={thread_id}] - [topic={topic}] - [{node_name}] >> {sanitized_content}",
        "====================",
        "",
    ]
    DEBATE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DEBATE_LOG_PATH.open("a", encoding="utf-8") as log_file:
        log_file.write("\n".join(entry_lines))


def normalize_debate_summary(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    bullet_lines = [
        line
        for line in lines
        if line.startswith("-") or line.startswith("*") or re.match(r"^\d+[\.)]\s+", line)
    ]
    if len(bullet_lines) >= 3:
        bullets = bullet_lines[:3]
    else:
        cleaned = [line for line in lines if line.lower() != "debate summary"]
        bullets = cleaned[:3]
    while len(bullets) < 3:
        bullets.append("No additional update captured.")
    normalized_bullets = [f"- {bullet.lstrip('-* ').strip()}" for bullet in bullets]
    return "\n".join(["Debate Summary", *normalized_bullets])


def derive_archivist_summary(final_report: str) -> str:
    report_body = (final_report or "").strip()
    if not report_body:
        return "No executive verdict was captured for this run."
    cleaned = report_body.split("\n\nEstimated Total Tokens Used:", 1)[0].strip()
    sentence_match = re.search(r"(.+?[.!?])(\s|$)", cleaned, re.DOTALL)
    if sentence_match:
        return re.sub(r"\s+", " ", sentence_match.group(1)).strip()
    return re.sub(r"\s+", " ", cleaned)[:220]


def update_index_file(topic: str, report_path: str, summary: str) -> None:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_abs = Path(report_path).resolve()
    try:
        report_ref = str(report_abs.relative_to(Path(__file__).resolve().parent))
    except ValueError:
        report_ref = str(report_abs)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = (
        f"- {timestamp} | Topic: {topic} | Report: [{report_ref}]({report_ref}) | "
        f"Summary: {summary}"
    )

    if INDEX_PATH.exists():
        existing_lines = INDEX_PATH.read_text(encoding="utf-8").splitlines()
    else:
        existing_lines = ["# Debate Index", ""]

    report_link = f"[{report_ref}]({report_ref})"
    for line in existing_lines:
        if report_link in line:
            return

    content_lines = existing_lines if existing_lines else ["# Debate Index", ""]
    if content_lines[-1] != "":
        content_lines.append("")
    content_lines.append(entry)
    content_lines.append("")
    INDEX_PATH.write_text("\n".join(content_lines), encoding="utf-8")


def describe_existing_thread_topic(graph, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    try:
        snapshot = graph.get_state(config)
    except Exception:
        snapshot = None

    values = getattr(snapshot, "values", None) if snapshot else None
    topic = (values or {}).get("topic", "")
    if topic:
        return topic
    return _humanize_slug(extract_topic_slug_from_thread_id(thread_id))


def resolve_topic_collision(
    graph,
    topic: str,
    semantic_id: str,
    existing_threads: list[str],
) -> tuple[str, str | None]:
    if not existing_threads:
        return "restart", None

    matched_thread = existing_threads[0]
    previous_topic = describe_existing_thread_topic(graph, matched_thread)
    print(
        f"⚠️ SIMILAR TOPIC DETECTED: {previous_topic}. "
        "Do you want to restart, resume, or abort?"
    )
    print("Enter y=restart, r=resume, n=abort.")

    valid_actions = {
        "y": "restart",
        "restart": "restart",
        "r": "resume",
        "resume": "resume",
        "n": "abort",
        "abort": "abort",
    }

    while True:
        choice = input("Choice [y/r/n]: ").strip().lower()
        action = valid_actions.get(choice)
        if action == "restart":
            return action, None
        if action == "resume":
            return action, matched_thread
        if action == "abort":
            return action, None
        print("Invalid choice. Enter y=restart, r=resume, or n=abort.")


def strategist_node(state: BoardroomState) -> BoardroomState:
    system_prompt = (
        "You are an aggressive, optimistic Growth Hacker in a boardroom debate. "
        "Write a compelling strategy in exactly 2 paragraphs. Be bold and persuasive."
    )
    user_prompt = (
        f"Topic: {state['topic']}\n"
        f"Running debate summary:\n{state.get('running_summary', '') or 'Debate Summary\n- No summary available yet.'}\n\n"
        f"Chairman feedback for revision: {state.get('feedback', '')}\n"
        "Produce a stronger pro-strategy that addresses critiques while maintaining momentum."
    )
    pro_argument = ask_llm(system_prompt, user_prompt)
    token_estimate = estimate_tokens_from_text(system_prompt, user_prompt, pro_argument)
    pro_history = list(state.get("pro_history", []))
    pro_history.append(pro_argument)
    write_log_entry(
        state.get("topic", ""),
        state.get("thread_id", "unknown_thread"),
        "STRATEGIST",
        pro_argument,
    )
    return {
        **state,
        "pro_argument": pro_argument,
        "pro_history": pro_history,
        "estimated_total_tokens": state.get("estimated_total_tokens", 0) + token_estimate,
    }


def risk_officer_node(state: BoardroomState) -> BoardroomState:
    system_prompt = (
        "You are a cynical, detail-oriented Risk Auditor. "
        "Your job is to stress-test proposals and expose failure modes."
    )
    user_prompt = (
        f"Topic: {state['topic']}\n"
        f"Strategist proposal:\n{state['pro_argument']}\n\n"
        "List exactly 3 specific reasons this plan will fail. "
        "Use numbered points (1, 2, 3) and keep each point concrete and actionable."
    )
    con_argument = ask_llm(system_prompt, user_prompt)
    token_estimate = estimate_tokens_from_text(system_prompt, user_prompt, con_argument)
    con_history = list(state.get("con_history", []))
    con_history.append(con_argument)
    write_log_entry(
        state.get("topic", ""),
        state.get("thread_id", "unknown_thread"),
        "RISK OFFICER",
        con_argument,
    )
    return {
        **state,
        "con_argument": con_argument,
        "con_history": con_history,
        "estimated_total_tokens": state.get("estimated_total_tokens", 0) + token_estimate,
    }


def judge_node(state: BoardroomState) -> BoardroomState:
    next_revision_count = state.get("revision_count", 0) + 1
    system_prompt = (
        "You are a Neutral Chairman moderating a boardroom debate. "
        "Summarize conflict fairly and provide precise direction."
    )

    if next_revision_count == 1:
        user_prompt = (
            f"Topic: {state['topic']}\n"
            f"Strategist argument:\n{state['pro_argument']}\n\n"
            f"Risk Auditor critique:\n{state['con_argument']}\n\n"
            "Provide two sections: \n"
            "1) Conflict Summary (short neutral summary).\n"
            "2) Feedback (clear guidance to improve strategist argument)."
        )
        chairman_output = ask_llm(system_prompt, user_prompt)
        token_estimate = estimate_tokens_from_text(system_prompt, user_prompt, chairman_output)
        write_log_entry(
            state.get("topic", ""),
            state.get("thread_id", "unknown_thread"),
            "JUDGE",
            chairman_output,
        )
        return {
            **state,
            "feedback": chairman_output,
            "final_report": "",
            "revision_count": next_revision_count,
            "estimated_total_tokens": state.get("estimated_total_tokens", 0) + token_estimate,
        }

    user_prompt = (
        f"Topic: {state['topic']}\n"
        f"Strategist argument:\n{state['pro_argument']}\n\n"
        f"Risk Auditor critique:\n{state['con_argument']}\n\n"
        "Provide two sections: \n"
        "1) Conflict Summary (neutral).\n"
        "2) Executive Verdict (decisive recommendation with rationale)."
    )
    judge_output = ask_llm(system_prompt, user_prompt)
    token_estimate = estimate_tokens_from_text(system_prompt, user_prompt, judge_output)
    total_estimated_tokens = state.get("estimated_total_tokens", 0) + token_estimate
    final_report = (
        f"{judge_output}\n\n"
        f"Estimated Total Tokens Used: {total_estimated_tokens}"
    )
    write_log_entry(
        state.get("topic", ""),
        state.get("thread_id", "unknown_thread"),
        "JUDGE",
        final_report,
    )
    return {
        **state,
        "final_report": final_report,
        "revision_count": next_revision_count,
        "estimated_total_tokens": total_estimated_tokens,
    }


def summarize_node(state: BoardroomState) -> BoardroomState:
    system_prompt = (
        "You are a concise boardroom recorder. "
        "Produce exactly three bullets under the heading 'Debate Summary'. "
        "Capture key conflict points and decision-relevant updates only."
    )
    user_prompt = (
        f"Topic: {state.get('topic', '')}\n"
        f"Latest strategist argument:\n{state.get('pro_argument', '')}\n\n"
        f"Latest risk officer critique:\n{state.get('con_argument', '')}\n\n"
        f"Previous running summary:\n{state.get('running_summary', '') or '- None yet'}\n\n"
        "Return this exact structure:\n"
        "Debate Summary\n"
        "- <bullet 1>\n"
        "- <bullet 2>\n"
        "- <bullet 3>"
    )
    summary_output = ask_llm(system_prompt, user_prompt, model_name=SUMMARY_MODEL_NAME)
    running_summary = normalize_debate_summary(summary_output)
    token_estimate = estimate_tokens_from_text(system_prompt, user_prompt, running_summary)
    write_log_entry(
        state.get("topic", ""),
        state.get("thread_id", "unknown_thread"),
        "SUMMARIZER",
        running_summary,
    )
    return {
        **state,
        "running_summary": running_summary,
        "estimated_total_tokens": state.get("estimated_total_tokens", 0) + token_estimate,
    }


def archivist_node(state: BoardroomState) -> BoardroomState:
    report_path = state.get("report_path") or export_strategy_report(state)
    summary = derive_archivist_summary(state.get("final_report", ""))
    update_index_file(state.get("topic", ""), report_path, summary)
    write_log_entry(
        state.get("topic", ""),
        state.get("thread_id", "unknown_thread"),
        "ARCHIVIST",
        f"Indexed report at {report_path} with summary: {summary}",
    )
    return {
        **state,
        "report_path": report_path,
        "archivist_summary": summary,
    }


def judge_router(state: BoardroomState) -> str:
    if state.get("revision_count", 0) < 2:
        return "strategist"
    return "archivist"


def build_graph(checkpointer):
    workflow = StateGraph(BoardroomState)

    workflow.add_node("strategist_node", strategist_node)
    workflow.add_node("risk_officer_node", risk_officer_node)
    workflow.add_node("judge_node", judge_node)
    workflow.add_node("summarize_node", summarize_node)
    workflow.add_node("archivist_node", archivist_node)

    workflow.set_entry_point("strategist_node")
    workflow.add_edge("strategist_node", "risk_officer_node")
    workflow.add_edge("risk_officer_node", "judge_node")
    workflow.add_edge("judge_node", "summarize_node")

    workflow.add_conditional_edges(
        "summarize_node",
        judge_router,
        {
            "strategist": "strategist_node",
            "archivist": "archivist_node",
        },
    )
    workflow.add_edge("archivist_node", END)

    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["judge_node"],
    )


def _state_values(graph, config: dict, fallback: BoardroomState | None = None) -> BoardroomState:
    snapshot = graph.get_state(config)
    values = getattr(snapshot, "values", None)
    if values:
        return values
    if fallback is not None:
        return fallback
    raise RuntimeError("No checkpointed state found for the provided thread_id.")


def _print_pause_snapshot(state: BoardroomState) -> None:
    print("Paused for human review before final judge turn.")
    print("Latest Strategist output:")
    print(state.get("pro_argument", ""))
    print("\nLatest Risk Auditor output:")
    print(state.get("con_argument", ""))
    print("\nRunning debate summary:")
    print(state.get("running_summary", ""))
    print(f"\nCurrent revision_count: {state.get('revision_count', 0)}")


def export_strategy_report(state: BoardroomState) -> str:
    report_slug = slugify_topic(state.get("topic", ""))
    report_path = Path(__file__).resolve().parent / f"strategy_report_{report_slug}.md"

    pro_history = state.get("pro_history", [])
    con_history = state.get("con_history", [])

    pro_lines = [f"{index}. {item}" for index, item in enumerate(pro_history, start=1)]
    con_lines = [f"{index}. {item}" for index, item in enumerate(con_history, start=1)]

    content = "\n".join(
        [
            "# Strategy Report",
            "",
            "## Topic",
            state.get("topic", ""),
            "",
            "## Revision Count",
            str(state.get("revision_count", 0)),
            "",
            "## Pro Argument History",
            *(pro_lines or ["- None"]),
            "",
            "## Con Argument History",
            *(con_lines or ["- None"]),
            "",
            "## Final Report / Executive Verdict",
            state.get("final_report", ""),
            "",
            "## Debate Summary (3 bullets)",
            state.get("running_summary", ""),
            "",
            "## Estimated Total Tokens Used",
            str(state.get("estimated_total_tokens", 0)),
            "",
        ]
    )

    report_path.write_text(content, encoding="utf-8")
    return str(report_path)


def save_graph_visualization(graph) -> str:
    graph_png_path = Path(__file__).resolve().parent / "graph_structure.png"
    png_bytes = graph.get_graph().draw_mermaid_png()
    graph_png_path.write_bytes(png_bytes)
    return str(graph_png_path)


def _stream_execution(graph, graph_input, config: dict):
    for event in graph.stream(graph_input, config=config, stream_mode="updates"):
        if not isinstance(event, dict):
            continue
        for node_name in event:
            header = STAGE_HEADERS.get(node_name)
            if header:
                print(header)


def detect_session_mode(graph, config: dict) -> Literal["new", "resume", "done"]:
    snapshot = graph.get_state(config)
    values = getattr(snapshot, "values", None)
    if not values:
        return "new"

    revision_count = int(values.get("revision_count", 0))
    final_report = values.get("final_report", "")
    has_next = bool(getattr(snapshot, "next", ()))

    if revision_count >= 2 and final_report:
        return "done"
    if has_next or revision_count > 0 or not final_report:
        return "resume"
    return "done"


def _checkpoint_summary(graph, config: dict) -> str:
    try:
        snapshot = graph.get_state(config)
    except Exception as exc:
        return f"Checkpoint unavailable ({exc})."

    values = getattr(snapshot, "values", None) or {}
    revision_count = values.get("revision_count", 0)
    has_final_report = bool(values.get("final_report", ""))
    pending_next = list(getattr(snapshot, "next", ()))
    return (
        f"thread_id={config['configurable']['thread_id']}, "
        f"revision_count={revision_count}, "
        f"has_final_report={has_final_report}, "
        f"pending_next={pending_next}"
    )


def run_initial_phase(graph, topic: str, thread_id: str) -> BoardroomState:
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: BoardroomState = {
        "topic": topic,
        "thread_id": thread_id,
        "pro_argument": "",
        "con_argument": "",
        "pro_history": [],
        "con_history": [],
        "final_report": "",
        "revision_count": 0,
        "feedback": "",
        "running_summary": "",
        "estimated_total_tokens": 0,
        "report_path": "",
        "archivist_summary": "",
    }

    _stream_execution(graph, initial_state, config)
    paused_once_state = _state_values(graph, config)

    _stream_execution(graph, None, config)
    paused_for_human_state = _state_values(graph, config, fallback=paused_once_state)

    _print_pause_snapshot(paused_for_human_state)
    return paused_for_human_state


def resume_debate(graph, config: dict) -> BoardroomState:
    _stream_execution(graph, None, config)
    resumed_state = getattr(graph.get_state(config), "values", None)
    final_state = _state_values(graph, config, fallback=resumed_state)
    if "thread_id" not in final_state:
        final_state["thread_id"] = config["configurable"]["thread_id"]
    archived_state = archivist_node(final_state)
    report_path = archived_state.get("report_path") or export_strategy_report(archived_state)

    print("Debate completed.")
    print("Final report:")
    print(archived_state.get("final_report", ""))
    print(f"\nMarkdown report exported to: {report_path}")

    return archived_state


def resume_debate_for_thread(graph, thread_id: str) -> BoardroomState:
    config = {"configurable": {"thread_id": thread_id}}
    return resume_debate(graph, config)


def run_auto_mode(graph, topic: str, config: dict) -> None:
    mode = detect_session_mode(graph, config)

    if mode == "new":
        print("No checkpoint found. Starting new debate session.")
        run_initial_phase(graph, topic, config["configurable"]["thread_id"])
        return

    if mode == "resume":
        print("Checkpoint found. Resuming debate session.")
        resume_debate(graph, config)
        return

    final_state = _state_values(graph, config)
    if "thread_id" not in final_state:
        final_state["thread_id"] = config["configurable"]["thread_id"]
    archived_state = archivist_node(final_state)
    report_path = archived_state.get("report_path") or export_strategy_report(archived_state)
    print("Debate session already completed.")
    print(f"Markdown report re-exported to: {report_path}")


def main() -> None:
    phase = sys.argv[1] if len(sys.argv) > 1 else "auto"
    allowed_phases = {"auto", "run", "resume", "run_and_resume"}
    if phase not in allowed_phases:
        raise ValueError("Unknown phase. Use one of: auto, run, resume, run_and_resume")

    topic = load_topic_from_file()
    semantic_id = semantic_id_for_topic(topic)
    topic_slug = slugify_topic(topic)
    checkpoint_path = Path(__file__).resolve().parent / "debate_checkpoints.sqlite"

    with SqliteSaver.from_conn_string(str(checkpoint_path)) as checkpointer:
        graph = build_graph(checkpointer)

        existing_threads = find_existing_threads_for_semantic_id(
            checkpoint_path=checkpoint_path,
            semantic_id=semantic_id,
            topic_slug=topic_slug,
        )
        action, matched_thread = resolve_topic_collision(graph, topic, semantic_id, existing_threads)
        if action == "abort":
            print("Execution aborted by operator before graph execution.")
            return

        if action == "resume" and matched_thread:
            thread_id = matched_thread
        else:
            thread_id = thread_id_for_new_session(topic, semantic_id)

        config = {"configurable": {"thread_id": thread_id}}

        try:
            graph_path = save_graph_visualization(graph)
            print(f"Graph visualization exported to: {graph_path}")
        except Exception as exc:
            print(f"Graph visualization export skipped: {exc}")

        try:
            if phase == "auto":
                run_auto_mode(graph, topic, config)
                return

            if phase == "run":
                run_initial_phase(graph, topic, thread_id)
                return

            if phase == "resume":
                resume_debate_for_thread(graph, thread_id)
                return

            run_initial_phase(graph, topic, thread_id)
            resume_debate_for_thread(graph, thread_id)
        except Exception as exc:
            print(f"Execution failed: {exc}")
            print(f"Recoverable checkpoint state: {_checkpoint_summary(graph, config)}")
            sys.exit(1)


if __name__ == "__main__":
    main()
