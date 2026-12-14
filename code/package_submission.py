"""Build clean code.zip from code/ excluding venv, .env, cache, datasets, and temporary files."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
STAGE_DIR = REPO_ROOT / "submission-stage"
OUT_ZIP = REPO_ROOT / "code.zip"

EXCLUDE_DIRS = {
    "venv",
    ".venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "cache",
    "traces_samples",
    "dataset",
    "data",
    ".git",
}

EXCLUDE_EXTS = {".pyc", ".pyo", ".zip"}


def _should_skip(rel_parts: tuple[str, ...], name: str) -> bool:
    if any(p in EXCLUDE_DIRS for p in rel_parts):
        return True
    if name == ".env" or name.startswith(".env."):
        return True
    if Path(name).suffix.lower() in EXCLUDE_EXTS:
        return True
    return False


def main() -> None:
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    copied = 0
    for item in CODE_DIR.rglob("*"):
        rel = item.relative_to(CODE_DIR)
        if _should_skip(rel.parts, item.name):
            continue
        dest = STAGE_DIR / rel
        if item.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest)
            copied += 1

    if OUT_ZIP.exists():
        OUT_ZIP.unlink()

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(STAGE_DIR.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(STAGE_DIR).as_posix())

    shutil.rmtree(STAGE_DIR)

    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        names = zf.namelist()
    print(f"Built {OUT_ZIP} ({OUT_ZIP.stat().st_size:,} bytes, {len(names)} files, copied={copied}).")
    for sample in [n for n in names if not n.startswith("traces/")]:
        print(" ", sample)
    trace_count = sum(1 for n in names if n.startswith("traces/"))
    print(f"  traces/* count: {trace_count}")


if __name__ == "__main__":
    main()
