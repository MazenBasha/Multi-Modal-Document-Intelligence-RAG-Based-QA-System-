from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def project_root() -> Path:
    """Return the repository root (the folder that contains `src/`)."""

    return Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path, base_dir: Optional[Path] = None) -> Path:
    """Resolve `path` to an absolute path.

    If `path` is relative, it is interpreted relative to `base_dir` (or the
    project root if `base_dir` is not provided).
    """

    p = Path(path)
    if not p.is_absolute():
        base = base_dir or project_root()
        p = base / p
    return p.resolve()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_dotenv_if_available(env_file: Optional[Path] = None) -> None:
    """Best-effort .env loading.

    If `python-dotenv` isn't installed, this is a no-op.
    """

    try:
        from dotenv import load_dotenv  # type: ignore
    except ImportError:
        return

    env_path = env_file or (project_root() / ".env")
    if env_path.exists():
        load_dotenv(env_path, override=False)


def getenv_str(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value


def getenv_int(name: str, default: int) -> int:
    raw = getenv_str(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def getenv_bool(name: str, default: bool = False) -> bool:
    raw = getenv_str(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"
