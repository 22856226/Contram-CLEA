#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "Usage: $0 <ability> <audit.jsonl> <function_bank.jsonl> <output_root> [task_count]" >&2
  exit 2
fi

ABILITY="$1"
AUDIT="$2"
FUNCTION_BANK="$3"
OUTPUT_ROOT="$4"
TASK_COUNT="${5:-40}"

case "$ABILITY" in
  execution|search|ambiguity|adaptability)
    REFLECTOR_PROMPT="code/prompts/skill_reflector_prompt.md"
    CURATOR_PROMPT="code/prompts/skill_curator_prompt.md"
    TOP_K=5
    ;;
  time)
    REFLECTOR_PROMPT="code/prompts/skill_reflector_prompt_time.md"
    CURATOR_PROMPT="code/prompts/skill_curator_prompt_time.md"
    TOP_K=8
    ;;
  *)
    echo "Unknown ability: $ABILITY" >&2
    exit 2
    ;;
esac

python code/scripts/07_build_skill_memory_bank.py \
  --audit "$AUDIT" \
  --function-bank "$FUNCTION_BANK" \
  --output-root "$OUTPUT_ROOT" \
  --ability "$ABILITY" \
  --task-count "$TASK_COUNT" \
  --min-trajectories 3 \
  --max-spans-per-trajectory 999 \
  --adaptive-fallback-max-spans-per-trajectory 24 \
  --adaptive-fallback-reflector-token-threshold 120000 \
  --top-k-memory "$TOP_K" \
  --reflector-prompt "$REFLECTOR_PROMPT" \
  --curator-prompt "$CURATOR_PROMPT" \
  --model gpt-5.5 \
  --reasoning-effort high
