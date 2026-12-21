#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BASELINE_ROOT.parents[1]
sys.path.insert(0, str(BASELINE_ROOT / "src"))

from awm_gaia2.io import read_json, stable_hash, utc_now, write_json, write_text  # noqa: E402


SHARED = (
    REPO_ROOT
    / "external"
    / "meta-agents-research-environments-main"
    / "gaia2-cli"
    / "shared"
)
RENDERER = SHARED / "render_agent_prompt.py"
ACE_BASE_RENDERER = SHARED / "render_agent_prompt_ace_base.py"
AWM_BASE_RENDERER = SHARED / "render_agent_prompt_awm_base.py"
DOCKERFILE = (
    REPO_ROOT
    / "external"
    / "meta-agents-research-environments-main"
    / "gaia2-cli"
    / "containers"
    / "openclaw"
    / "Dockerfile"
)
WRAPPER = BASELINE_ROOT / "runtime" / "render_agent_prompt_awm_wrapper.py"
STATE_ROOT = BASELINE_ROOT / "runs" / "_renderer_adapter_state"
MANIFEST = STATE_ROOT / "install_manifest.json"
COPY_LINE = "COPY shared/render_agent_prompt_awm_base.py /opt/render_agent_prompt_awm_base.py"
ANCHOR_LINE = "COPY shared/render_agent_prompt.py /opt/render_agent_prompt.py"
MARKER = "AWM_GAIA2_RENDERER_WRAPPER_V1"
ACE_MARKER = "ACE_GAIA2_RENDERER_WRAPPER_V1"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def status() -> dict:
    renderer_text = _text(RENDERER) if RENDERER.is_file() else ""
    dockerfile_text = _text(DOCKERFILE) if DOCKERFILE.is_file() else ""
    return {
        "renderer_exists": RENDERER.is_file(),
        "dockerfile_exists": DOCKERFILE.is_file(),
        "wrapper_source_exists": WRAPPER.is_file(),
        "adapter_installed": MARKER in renderer_text,
        "ace_adapter_was_active": ACE_MARKER in renderer_text,
        "awm_base_renderer_exists": AWM_BASE_RENDERER.is_file(),
        "dockerfile_copies_awm_base": COPY_LINE in dockerfile_text,
        "state_manifest_exists": MANIFEST.is_file(),
    }


def _select_clean_base(renderer_text: str) -> Path:
    if ACE_MARKER in renderer_text:
        if not ACE_BASE_RENDERER.is_file():
            raise RuntimeError("ACE wrapper is active but its delegated base renderer is missing")
        return ACE_BASE_RENDERER
    if MARKER in renderer_text:
        if not AWM_BASE_RENDERER.is_file():
            raise RuntimeError("AWM wrapper is active but its delegated base renderer is missing")
        return AWM_BASE_RENDERER
    return RENDERER


def apply() -> dict:
    current = status()
    if not all(
        current[key]
        for key in ("renderer_exists", "dockerfile_exists", "wrapper_source_exists")
    ):
        raise RuntimeError(f"AWM adapter prerequisites are incomplete: {current}")
    if current["adapter_installed"]:
        if not current["awm_base_renderer_exists"] or not current["dockerfile_copies_awm_base"]:
            raise RuntimeError("partial AWM adapter installation detected")
        return current

    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    current_renderer = _text(RENDERER)
    current_dockerfile = _text(DOCKERFILE)
    if COPY_LINE in current_dockerfile:
        raise RuntimeError("Dockerfile already contains the AWM base-renderer copy line")
    if ANCHOR_LINE not in current_dockerfile:
        raise RuntimeError("OpenClaw Dockerfile renderer copy anchor is missing")
    clean_base = _select_clean_base(current_renderer)

    shutil.copy2(RENDERER, STATE_ROOT / "render_agent_prompt.py.previous")
    shutil.copy2(DOCKERFILE, STATE_ROOT / "Dockerfile.previous")
    shutil.copy2(clean_base, AWM_BASE_RENDERER)
    shutil.copy2(WRAPPER, RENDERER)
    write_text(
        DOCKERFILE,
        current_dockerfile.replace(
            ANCHOR_LINE, ANCHOR_LINE + "\n" + COPY_LINE, 1
        ),
    )
    manifest = {
        "schema_version": "awm_gaia2_renderer_install_v1",
        "status": "installed",
        "installed_at": utc_now(),
        "delegated_base_source": str(clean_base),
        "previous_renderer_sha256": stable_hash(current_renderer),
        "previous_dockerfile_sha256": stable_hash(current_dockerfile),
        "installed_renderer_sha256": stable_hash(_text(RENDERER)),
        "installed_base_renderer_sha256": stable_hash(_text(AWM_BASE_RENDERER)),
        "installed_dockerfile_sha256": stable_hash(_text(DOCKERFILE)),
    }
    write_json(MANIFEST, manifest)
    checked = status()
    if not (
        checked["adapter_installed"]
        and checked["awm_base_renderer_exists"]
        and checked["dockerfile_copies_awm_base"]
    ):
        raise RuntimeError("AWM renderer adapter verification failed")
    return {**checked, "manifest": manifest}


def restore(force: bool = False) -> dict:
    if not MANIFEST.is_file():
        raise RuntimeError("no AWM renderer adapter install manifest exists")
    manifest = read_json(MANIFEST)
    previous_renderer = STATE_ROOT / "render_agent_prompt.py.previous"
    previous_dockerfile = STATE_ROOT / "Dockerfile.previous"
    if not previous_renderer.is_file() or not previous_dockerfile.is_file():
        raise RuntimeError("AWM adapter backups are incomplete")
    if not force:
        if stable_hash(_text(RENDERER)) != manifest.get("installed_renderer_sha256"):
            raise RuntimeError("installed renderer drifted; review before --force restore")
        if stable_hash(_text(DOCKERFILE)) != manifest.get("installed_dockerfile_sha256"):
            raise RuntimeError("installed Dockerfile drifted; review before --force restore")
    shutil.copy2(previous_renderer, RENDERER)
    shutil.copy2(previous_dockerfile, DOCKERFILE)
    if AWM_BASE_RENDERER.exists():
        AWM_BASE_RENDERER.unlink()
    manifest.update({"status": "restored", "restored_at": utc_now()})
    write_json(MANIFEST, manifest)
    return status()


def main() -> None:
    parser = argparse.ArgumentParser(description="Install or restore isolated AWM renderer")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--apply", action="store_true")
    group.add_argument("--restore", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.force and not args.restore:
        parser.error("--force is valid only with --restore")
    result = apply() if args.apply else restore(args.force) if args.restore else status()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
