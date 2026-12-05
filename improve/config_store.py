"""Versioned agent configuration store with draft, approve, and one-click rollback (Section 11)."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from app.config import BASE_DIR

DEFAULT_CONFIG_DIR = BASE_DIR / "config" / "versions"
DEFAULT_ACTIVE_FILE = BASE_DIR / "config" / "active_version.json"


def ensure_initial_config(
    config_dir: Path | None = None,
    active_file: Path | None = None,
) -> dict[str, Any]:
    """Ensure v1 active config exists."""
    cdir = config_dir or DEFAULT_CONFIG_DIR
    afile = active_file or DEFAULT_ACTIVE_FILE
    cdir.mkdir(parents=True, exist_ok=True)
    afile.parent.mkdir(parents=True, exist_ok=True)

    v1_path = cdir / "v1.json"
    if not v1_path.exists():
        v1_path.write_text(
            json.dumps(
                {
                    "version": "v1",
                    "prompt_addendum": "",
                    "kb_additions": [],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if not afile.exists():
        state = {"active_version": "v1", "history": ["v1"]}
        afile.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return state

    return json.loads(afile.read_text(encoding="utf-8"))


def get_active_config(
    config_dir: Path | None = None,
    active_file: Path | None = None,
) -> dict[str, Any]:
    cdir = config_dir or DEFAULT_CONFIG_DIR
    afile = active_file or DEFAULT_ACTIVE_FILE
    state = ensure_initial_config(cdir, afile)
    ver = state["active_version"]
    return json.loads((cdir / f"{ver}.json").read_text(encoding="utf-8"))


def create_draft_version(
    *,
    prompt_addendum: str = "",
    kb_addition: dict[str, str] | None = None,
    config_dir: Path | None = None,
    active_file: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Create a new draft version based on the current active config without activating it."""
    cdir = config_dir or DEFAULT_CONFIG_DIR
    afile = active_file or DEFAULT_ACTIVE_FILE
    base = get_active_config(cdir, afile)

    existing_nums = []
    for p in cdir.glob("v*.json"):
        stem = p.stem.split("_")[0]
        if stem.startswith("v") and stem[1:].isdigit():
            existing_nums.append(int(stem[1:]))
    next_num = (max(existing_nums) + 1) if existing_nums else 2
    draft_ver = f"v{next_num}"

    kb_list = list(base.get("kb_additions") or [])
    if kb_addition:
        kb_list.append(kb_addition)

    combined_prompt = "\n".join(
        p for p in [base.get("prompt_addendum", ""), prompt_addendum] if p
    ).strip()

    draft_cfg = {
        "version": draft_ver,
        "parent_version": base["version"],
        "prompt_addendum": combined_prompt,
        "kb_additions": kb_list,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (cdir / f"{draft_ver}.json").write_text(json.dumps(draft_cfg, indent=2), encoding="utf-8")
    return draft_ver, draft_cfg


def activate_version(
    version: str,
    config_dir: Path | None = None,
    active_file: Path | None = None,
) -> dict[str, Any]:
    """Promote a draft version to active after operator approval."""
    cdir = config_dir or DEFAULT_CONFIG_DIR
    afile = active_file or DEFAULT_ACTIVE_FILE
    state = ensure_initial_config(cdir, afile)
    if not (cdir / f"{version}.json").exists():
        raise FileNotFoundError(f"Config version {version} not found")

    history = list(state.get("history") or ["v1"])
    if state["active_version"] != version:
        history.append(version)
    new_state = {"active_version": version, "history": history}
    afile.write_text(json.dumps(new_state, indent=2), encoding="utf-8")
    return new_state


def rollback_version(
    config_dir: Path | None = None,
    active_file: Path | None = None,
) -> dict[str, Any]:
    """One-click rollback to the previous active config version."""
    cdir = config_dir or DEFAULT_CONFIG_DIR
    afile = active_file or DEFAULT_ACTIVE_FILE
    state = ensure_initial_config(cdir, afile)
    history = list(state.get("history") or ["v1"])
    if len(history) <= 1:
        return {"rolled_back": False, "active_version": state["active_version"], "history": history}

    history.pop()
    prev = history[-1]
    new_state = {"active_version": prev, "history": history}
    afile.write_text(json.dumps(new_state, indent=2), encoding="utf-8")
    return {"rolled_back": True, "active_version": prev, "history": history}
