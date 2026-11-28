"""Smoke-test an INSTALLED ask-or-act (a wheel from PyPI, TestPyPI or `uv build`).

Run it with the Python of a fresh virtual environment where only the wheel is installed,
in isolated mode and from an empty folder, so nothing is imported from a checkout:

    cd "$(mktemp -d)" && /path/to/venv/bin/python -I /path/to/smoke_installed.py 1.0.0rc1

It checks that:

1. the package is imported from site-packages, at the expected version (`--version` too);
2. every module in the package imports, and the study-only modules are absent;
3. EVERY command and subcommand answers `--help` (found by walking the real parser, so
   a new command is covered without editing this file);
4. the file workflow works end to end on the demo data, with no network: demo, check,
   thresholds, metrics, compare, report, gate and changelog.

Exit code 0 when all pass; the first failure stops it with its output.
No network, no API keys: the commands it runs read and write local files only.
"""

import argparse
import csv
import importlib
import pkgutil
import shutil
import subprocess
import sys
from pathlib import Path

EXCLUDED = ("ask_or_act.study_analysis", "ask_or_act.study_fakes")  # see pyproject.toml


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def run(cli: str, *args: str, ok: tuple[int, ...] = (0,)) -> str:
    proc = subprocess.run([cli, *args], capture_output=True, text=True, check=False)
    if proc.returncode not in ok:
        fail(f"`ask-or-act {' '.join(args)}` exited {proc.returncode}\n{proc.stdout}{proc.stderr}")
    return proc.stdout


def commands(parser: argparse.ArgumentParser, path: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Every command path under ``parser``, e.g. ("study", "status")."""
    out = [path]
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                out += commands(sub, (*path, name))
    return out


def main() -> int:
    if len(sys.argv) != 2:
        fail("usage: smoke_installed.py EXPECTED_VERSION")
    expected = sys.argv[1]

    import ask_or_act
    from ask_or_act import cli as cli_module

    where = Path(ask_or_act.__file__).resolve()
    if "site-packages" not in where.parts:
        fail(f"imported from {where}, not from an installed wheel")
    if ask_or_act.__version__ != expected:
        fail(f"version {ask_or_act.__version__}, expected {expected}")
    print(f"ok  installed {expected} at {where.parent}")

    names = sorted(m.name for m in pkgutil.walk_packages(ask_or_act.__path__, prefix="ask_or_act."))
    for name in names:
        if name != "ask_or_act.__main__":  # importing it runs the CLI; --help covers it
            importlib.import_module(name)
    for name in EXCLUDED:
        if name in names:
            fail(f"{name} is in the wheel")
    print(f"ok  {len(names)} modules import; study-only modules absent")

    exe = shutil.which("ask-or-act", path=str(Path(sys.executable).parent))
    if exe is None:
        fail("the ask-or-act console script isn't next to this Python")
    assert exe is not None
    if run(exe, "--version").strip() != f"ask-or-act {expected}":
        fail("--version doesn't match")
    paths = commands(cli_module.build_parser())
    for p in paths:
        if not run(exe, *p, "--help").startswith("usage: ask-or-act"):
            fail(f"`{' '.join(p)} --help` printed no usage line")
    print(
        f"ok  --help on all {len(paths)} commands: "
        + ", ".join(" ".join(p) or "(top)" for p in paths)
    )

    work = Path.cwd()
    run(exe, "demo", "--dir", "demo", "-q")
    data = work / "demo" / "support-tickets.csv"
    if not (work / "demo" / "report.html").is_file():
        fail("demo wrote no report")
    # A second decider on the same ids, for compare/gate: the same answers, coarser
    # confidence (rounded to tenths).
    with data.open(newline="") as f:
        rows = list(csv.DictReader(f))
    other = work / "coarse.csv"
    with other.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow(r | {"confidence": f"{round(float(r['confidence']), 1):.1f}"})
    run(exe, "check", str(data))
    run(exe, "thresholds", str(data), "--json")
    run(exe, "metrics", str(data), "--json")
    run(exe, "metrics", str(data), "--all", "-q")
    run(exe, "compare", str(data), str(other), "--json")
    run(exe, "report", str(data), str(other), "-o", str(work / "r.html"))
    if "<html" not in (work / "r.html").read_text(encoding="utf-8").lower():
        fail("report wrote no HTML")
    run(exe, "gate", str(data), "--baseline", str(data), "--no-config", "--json", "--no-record")
    run(exe, "changelog", "--file", str(work / "log.jsonl"), "--no-config")
    print("ok  demo, check, thresholds, metrics, compare, report, gate, changelog")
    return 0


if __name__ == "__main__":
    sys.exit(main())
