"""Shared helpers: logging, subprocess wrappers, hashing, atomic writes, progress."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

console = Console(stderr=True)
log = logging.getLogger("sanjaya")


def setup_logging(logs_dir: Path | None, verbose: bool = False) -> None:
    root = logging.getLogger("sanjaya")
    if getattr(root, "_sanjaya_configured", False):
        return
    root.setLevel(logging.DEBUG)
    handler = RichHandler(console=console, show_path=False, rich_tracebacks=True, markup=False)
    handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.addHandler(handler)
    if logs_dir:
        logs_dir.mkdir(parents=True, exist_ok=True)
        import time

        fh = logging.FileHandler(logs_dir / f"sanjaya-{time.strftime('%Y%m%d')}.log", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(fh)
    root._sanjaya_configured = True  # type: ignore[attr-defined]


def progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
        disable=not console.is_terminal,
    )


class ToolError(RuntimeError):
    pass


def which(name: str) -> str | None:
    return shutil.which(name)


def run(cmd: Sequence[str | os.PathLike], *, check: bool = True, input: bytes | None = None,
        capture: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess:
    args = [str(c) for c in cmd]
    log.debug("run: %s", " ".join(args))
    try:
        res = subprocess.run(args, input=input, capture_output=capture, timeout=timeout, check=False)
    except FileNotFoundError as e:
        raise ToolError(f"{args[0]} not found on PATH") from e
    if check and res.returncode != 0:
        err = (res.stderr or b"").decode("utf-8", "replace")[-4000:]
        raise ToolError(f"command failed ({res.returncode}): {' '.join(args[:12])} ...\n{err}")
    return res


def ffprobe_json(path: Path) -> dict:
    res = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])
    return json.loads(res.stdout or b"{}")


def hash_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    """Content hash (BLAKE2b-128). Stable identity for the catalog and caches."""
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_hash(obj) -> str:
    data = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False).encode()
    return hashlib.blake2b(data, digest_size=12).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def chunks(seq: Sequence, n: int) -> Iterator[Sequence]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


@contextmanager
def tempdir(prefix: str = "sanjaya-", base: Path | None = None) -> Iterator[Path]:
    if base:
        base.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=prefix, dir=base))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def fmt_mmss(seconds: float, decimals: int = 1) -> str:
    seconds = max(0.0, seconds)
    m = int(seconds // 60)
    s = seconds - 60 * m
    if decimals <= 0:
        return f"{m:02d}:{round(s):02d}"
    w = 3 + decimals
    return f"{m:02d}:{s:0{w}.{decimals}f}"


def safe_name(text: str, max_len: int = 80) -> str:
    """File-system safe (ext4 + NTFS) component that keeps Unicode."""
    bad = '<>:"/\\|?*\0'
    out = "".join("_" if (c in bad or ord(c) < 32) else c for c in text).strip().rstrip(". ")
    out = " ".join(out.split())
    return (out[:max_len].rstrip(". ") or "untitled")


def flatten(items: Iterable[Iterable]) -> list:
    return [x for it in items for x in it]
