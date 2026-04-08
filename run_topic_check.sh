#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

PYTHON_BIN="LangGraph/.venv/bin/python"
TARGET_SCRIPT="LangGraph/boardroom_debate.py"
TOPIC_FILE="LangGraph/input_topic.txt"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Error: ${PYTHON_BIN} not found or not executable."
  exit 1
fi

if [[ ! -f "${TOPIC_FILE}" ]]; then
  echo "Error: ${TOPIC_FILE} does not exist."
  exit 1
fi

echo "[1/6] Compile check"
"${PYTHON_BIN}" -m py_compile "${TARGET_SCRIPT}"

echo "[2/6] Reading topic slug from ${TOPIC_FILE}"
SLUG="$(${PYTHON_BIN} - <<'PY'
import re
from pathlib import Path

p = Path("LangGraph/input_topic.txt")
topic = next((ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()), "")
if not topic:
    raise SystemExit("Error: input_topic.txt has no non-empty topic line.")
slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
slug = re.sub(r"_+", "_", slug) or "untitled_topic"
print(slug)
PY
)"

LOG_PATH="LangGraph/debate_log.txt"
REPORT_PATH="LangGraph/strategy_report_${SLUG}.md"
INDEX_PATH="LangGraph/index.md"

echo "Topic slug: ${SLUG}"

echo "[3/6] First auto run (new topic should start/pause if no checkpoint)"
"${PYTHON_BIN}" "${TARGET_SCRIPT}" auto

echo "[4/6] Second auto run (should resume/complete for same topic)"
printf 'r\n' | "${PYTHON_BIN}" "${TARGET_SCRIPT}" auto

echo "[5/6] Checking generated artifacts"
test -f "${LOG_PATH}"
test -f "${REPORT_PATH}"
test -f "${INDEX_PATH}"
ls -l "${LOG_PATH}" "${REPORT_PATH}" "${INDEX_PATH}"

echo "[6/6] Validating report structure"
grep -n "^## Topic$" "${REPORT_PATH}"
grep -n "^## Revision Count$" "${REPORT_PATH}"

echo "Done. Topic-scoped run/resume checks passed for slug: ${SLUG}"
