# CONTRAMEM overlay for the standard GAIA2/OpenClaw runtime.
#
# Build from the repository root after tagging the clean upstream image as
# localhost/gaia2-oc:upstream.

ARG BASE_IMAGE=localhost/gaia2-oc:upstream
FROM ${BASE_IMAGE}

COPY patches/render_agent_prompt_skill_function_runtime.py /opt/render_agent_prompt.py
COPY patches/rtm_tool_guard.py /opt/rtm_tool_guard.py

RUN chmod +x /opt/rtm_tool_guard.py && \
    mkdir -p /opt/rtm-real-gaia2 && \
    for cmd in calendar contacts emails messages chats rent-a-flat city cabs shopping cloud-drive; do \
        if [ -e "/home/agent/bin/$cmd" ]; then \
            mv "/home/agent/bin/$cmd" "/opt/rtm-real-gaia2/$cmd"; \
            ln -s /opt/rtm_tool_guard.py "/home/agent/bin/$cmd"; \
        fi; \
    done
