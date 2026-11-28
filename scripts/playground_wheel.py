"""Pin the playground to a published wheel: write playground/wheel.json.

    uv run python scripts/playground_wheel.py 1.0.0rc2 --index testpypi
    uv run python scripts/playground_wheel.py 1.0.0 --index pypi

It reads the index's JSON API for that version, downloads the wheel, checks its sha256
against what the index states, and writes {version, url, sha256}. The page checks the
same sha256 in the browser before installing the wheel. Reads public package metadata
only; sends nothing about you or your files.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

INDEXES = {"testpypi": "https://test.pypi.org", "pypi": "https://pypi.org"}
OUT = Path(__file__).resolve().parents[1] / "playground" / "wheel.json"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        data: bytes = r.read()
        return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("version")
    ap.add_argument("--index", choices=sorted(INDEXES), required=True)
    args = ap.parse_args(argv)
    meta = json.loads(_get(f"{INDEXES[args.index]}/pypi/ask-or-act/{args.version}/json"))
    wheels = [u for u in meta["urls"] if u["packagetype"] == "bdist_wheel"]
    if len(wheels) != 1:
        print(f"expected one wheel for {args.version}, found {len(wheels)}", file=sys.stderr)
        return 1
    w = wheels[0]
    got = hashlib.sha256(_get(w["url"])).hexdigest()
    if got != w["digests"]["sha256"]:
        print(f"sha256 mismatch: downloaded {got}, index says {w['digests']['sha256']}")
        return 1
    pin = {"version": args.version, "url": w["url"], "sha256": got}
    OUT.write_text(json.dumps(pin, indent=2) + "\n")
    print(f"wrote {OUT}: {w['filename']} {got}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
