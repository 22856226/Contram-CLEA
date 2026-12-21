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

from ace_gaia2.io import read_json, stable_hash, utc_now, write_json, write_text  # noqa: E402


SHARED = REPO_ROOT / "external" / "meta-agents-research-environments-main" / "gaia2-cli" / "shared"
RENDERER = SHARED / "render_agent_prompt.py"
BASE_RENDERER = SHARED / "render_agent_prompt_ace_base.py"
DOCKERFILE = (
    REPO_ROOT
    / "external"
    / "meta-agents-research-environments-main"
    / "gaia2-cli"
    / "containers"
    / "openclaw"
    / "Dockerfile"
)
WRAPPER = BASELINE_ROOT / "runtime" / "render_agent_prompt_ace_wrapper.py"
STATE_ROOT = BASELINE_ROOT / "runs" / "_renderer_adapter_state"
MANIFEST = STATE_ROOT / "install_manifest.json"
COPY_LINE = "COPY shared/render_agent_prompt_ace_base.py /opt/render_agent_prompt_ace_base.py"
ANCHOR_LINE = "COPY shared/render_agent_prompt.py /opt/render_agent_prompt.py"
MARKER = "ACE_GAIA2_RENDERER_WRAPPER_V1"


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
        "base_renderer_exists": BASE_RENDERER.is_file(),
        "dockerfile_copies_base_renderer": COPY_LINE in dockerfile_text,
        "state_manifest_exists": MANIFEST.is_file(),
    }


def apply() -> dict:
    current = status()
    if not all(current[key] for key in ("renderer_exists", "dockerfile_exists", "wrapper_source_exists")):
        raise RuntimeError(f"renderer adapter prerequisites are incomplete: {current}")
    if current["adapter_installed"]:
        if not current["base_renderer_exists"] or not current["dockerfile_copies_base_renderer"]:
            raise RuntimeError("partial ACE adapter installation detected")
        return current

    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    original_renderer = _text(RENDERER)
    original_dockerfile = _text(DOCKERFILE)
    if COPY_LINE in original_dockerfile:
        raise RuntimeError("Dockerfile already contains the ACE base-renderer copy line")
    if ANCHOR_LINE not in original_dockerfile:
        raise RuntimeError("OpenClaw Dockerfile renderer copy anchor is missing")
    shutil.copy2(RENDERER, STATE_ROOT / "render_agent_prompt.py.original")
    shutil.copy2(DOCKERFILE, STATE_ROOT / "Dockerfile.original")
    shutil.copy2(RENDERER, BASE_RENDERER)
    shutil.copy2(WRAPPER, RENDERER)
    installed_dockerfile = original_dockerfile.replace(
        ANCHOR_LINE,
        ANCHOR_LINE + "\n" + COPY_LINE,
        1,
    )
    write_text(DOCKERFILE, installed_dockerfile)
    manifest = {
        "schema_version": "ace_gaia2_renderer_install_v1",
        "status": "installed",
        "installed_at": utc_now(),
        "original_renderer_sha256": stable_hash(original_renderer),
        "original_dockerfile_sha256": stable_hash(original_dockerfile),
        "installed_renderer_sha256": stable_hash(_text(RENDERER)),
        "installed_base_renderer_sha256": stable_hash(_text(BASE_RENDERER)),
        "installed_dockerfile_sha256": stable_hash(_text(DOCKERFILE)),
    }
    write_json(MANIFEST, manifest)
    checked = status()
    if not (
        checked["adapter_installed"]
        and checked["base_renderer_exists"]
        and checked["dockerfile_copies_base_renderer"]
    ):
        raise RuntimeError("ACE renderer adapter verification failed after installation")
    return {**checked, "manifest": manifest}


def restore(force: bool = False) -> dict:
    if not MANIFEST.is_file():
        raise RuntimeError("no renderer adapter install manifest exists")
    manifest = read_json(MANIFEST)
    original_renderer = STATE_ROOT / "render_agent_prompt.py.original"
    original_dockerfile = STATE_ROOT / "Dockerfile.original"
    if not original_renderer.is_file() or not original_dockerfile.is_file():
        raise RuntimeError("renderer adapter backups are incomplete")
    if not force:
        expected = manifest.get("installed_renderer_sha256")
        observed = stable_hash(_text(RENDERER)) if RENDERER.is_file() else None
        if expected and observed != expected:
            raise RuntimeError("installed renderer changed after ACE setup; use --force only after reviewing the diff")
        expected_dockerfile = manifest.get("installed_dockerfile_sha256")
        observed_dockerfile = stable_hash(_text(DOCKERFILE)) if DOCKERFILE.is_file() else None
        if expected_dockerfile and observed_dockerfile != expected_dockerfile:
            raise RuntimeError("Dockerfile changed after ACE setup; use --force only after reviewing the diff")
    shutil.copy2(original_renderer, RENDERER)
    shutil.copy2(original_dockerfile, DOCKERFILE)
    if BASE_RENDERER.exists():
        BASE_RENDERER.unlink()
    manifest.update({"status": "restored", "restored_at": utc_now()})
    write_json(MANIFEST, manifest)
    return status()


def main() -> None:
    parser = argparse.ArgumentParser(description="Install or restore the isolated ACE prompt renderer adapter.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--apply", action="store_true")
    group.add_argument("--restore", action="store_true")
    parser.add_argument("--force", action="store_true", help="Only affects --restore after a reviewed drift.")
    args = parser.parse_args()
    if args.force and not args.restore:
        parser.error("--force is valid only with --restore")
    if args.apply:
        result = apply()
    elif args.restore:
        result = restore(force=args.force)
    else:
        result = status()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
