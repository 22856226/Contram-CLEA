# Unified Time runtime used by both no-memory and memory conditions.
#
# The shared environment provides an authoritative simulated clock, neutral
# timer ticks, and protection against accidental empty finals. It deliberately
# disables strategy coaching and sleep rewriting. The memory condition is
# distinguished only by whether a runtime memory directory is mounted.

ARG BASE_IMAGE=localhost/gaia2-oc:contramem-standard
FROM ${BASE_IMAGE}

COPY patches/time_runtime/AGENTS_TEMPLATE.md /opt/AGENTS_TEMPLATE.md
COPY patches/time_runtime/launch.mjs /opt/chatbot/launch.mjs
COPY patches/time_runtime/gaia2_adapter.py /opt/gaia2_adapter.py
COPY patches/render_agent_prompt_skill_function_runtime.py /opt/render_agent_prompt.py

ENV GAIA2_AUTHORITATIVE_SIM_CLOCK=1 \
    GAIA2_TIME_OBLIGATION_NOTICE=0 \
    GAIA2_TIME_SLEEP_CONTROLLER=0 \
    GAIA2_TIME_IDLE_SLEEP=0 \
    GAIA2_TIME_TICK_SECONDS=15 \
    GAIA2_TIME_TICK_MAX=24 \
    GAIA2_DROP_EMPTY_TIME_FINAL=1
