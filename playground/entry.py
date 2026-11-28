"""The playground's glue between the page and ask-or-act.

It runs inside Pyodide (CPython compiled to WebAssembly) in the visitor's browser, and
under normal CPython in tests/test_playground.py. Every result comes from running the
real CLI, `ask_or_act.cli.main(argv)`, exactly as a terminal would; this file only
builds argument lists, captures what is printed and reads back the files written.

Nothing here touches the network: files live in Pyodide's in-memory file system.
"""

import contextlib
import io
import os
import re
import shlex
import shutil
from pathlib import Path
from typing import Any

from ask_or_act import __version__, demo
from ask_or_act.cli import main

os.environ["NO_COLOR"] = "1"  # plain text for the page's terminal pane
DEFAULT_ALPHA = 0.1
FORMATS = (".csv", ".tsv", ".jsonl")


def version() -> str:
    return __version__


def _run(argv: list[str]) -> dict[str, Any]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            code = main(argv)
        except SystemExit as exc:  # argparse errors and --help
            code = exc.code if isinstance(exc.code, int) else 1
    return {"cmd": "ask-or-act " + shlex.join(argv), "code": code, "output": buf.getvalue()}


def _fresh(base: Path, name: str) -> Path:
    folder = base / name
    shutil.rmtree(folder, ignore_errors=True)
    return folder


def _alpha_args(alpha: float) -> list[str]:
    return [] if alpha == DEFAULT_ALPHA else ["--alpha", f"{alpha:g}"]


def run_demo(base: str, seed: int, overconfidence: float, alpha: float) -> dict[str, Any]:
    """`ask-or-act demo` with the page's settings, then the same file at the chosen α."""
    root = Path(base)
    os.chdir(root)
    folder = _fresh(root, "ask-or-act-demo")
    argv = ["demo"]
    if seed != demo.SEED:
        argv += ["--seed", str(seed)]
    if overconfidence != demo.OVERCONFIDENCE:
        argv += ["--overconfidence", f"{overconfidence:g}"]
    steps = [_run(argv)]
    data = Path(folder.name) / demo.FILE_NAME
    report = Path(folder.name) / demo.REPORT_NAME
    if steps[0]["code"] == 0 and alpha != DEFAULT_ALPHA:
        # The demo prints α = 0.1; show the stricter or looser target the visitor chose.
        steps.append(_run(["thresholds", str(data), *_alpha_args(alpha)]))
        steps.append(
            _run(
                ["report", str(data), *_alpha_args(alpha), "--title", demo.TITLE, "-o", str(report)]
            )
        )
    return _result(steps, root / report, root / data)


def safe_name(name: str) -> str:
    """A file name safe to write: its last path part, odd characters replaced."""
    stem = Path(name.replace("\\", "/")).name
    suffix = Path(stem).suffix.lower()
    if suffix not in FORMATS:
        raise ValueError(f"use a .csv, .tsv or .jsonl file (got {stem!r})")
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(stem).stem).strip("._") or "predictions"
    return clean[:60] + suffix


def run_file(base: str, name: str, data: Any, alpha: float) -> dict[str, Any]:
    """check, thresholds, metrics and report on the visitor's own file.

    ``data`` is bytes, or in Pyodide the page's Uint8Array (a JsProxy with to_bytes).
    """
    if hasattr(data, "to_bytes"):
        data = data.to_bytes()
    root = Path(base)
    os.chdir(root)
    folder = _fresh(root, "your-file")
    folder.mkdir(parents=True)
    path = Path(folder.name) / safe_name(name)
    (root / path).write_bytes(data)
    report = Path(folder.name) / "report.html"
    steps = [_run(["check", str(path)])]
    if steps[0]["code"] == 0:
        steps.append(_run(["thresholds", str(path), *_alpha_args(alpha)]))
        steps.append(_run(["metrics", str(path)]))
        steps.append(_run(["report", str(path), *_alpha_args(alpha), "-o", str(report)]))
    return _result(steps, root / report, None)


def _result(steps: list[dict[str, Any]], report: Path, data: Path | None) -> dict[str, Any]:
    return {
        "steps": steps,
        "report": report.read_text(encoding="utf-8") if report.is_file() else None,
        "csv": data.read_text(encoding="utf-8") if data is not None and data.is_file() else None,
    }
