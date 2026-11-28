"""The browser playground (playground/, M8b), checked under normal CPython. No network.

playground/entry.py is the only Python the page runs besides ask-or-act itself; here it
runs on the real CLI exactly as Pyodide runs it. The static checks keep the page's
Content-Security-Policy in step with what it loads. scripts/check_playground.py drives
the real page in a browser (in the Playground workflow).
"""

import base64
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType
from urllib.parse import urlparse

import pytest

from ask_or_act import demo

ROOT = Path(__file__).parent.parent
PLAY = ROOT / "playground"


def _entry() -> ModuleType:
    spec = importlib.util.spec_from_file_location("playground_entry", PLAY / "entry.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def entry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    # entry.py chdirs into its work folder, as it does in the browser; monkeypatch puts
    # the working directory back after each test.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NO_COLOR", "1")
    return _entry()


def _cmds(result: dict[str, object]) -> list[str]:
    steps = result["steps"]
    assert isinstance(steps, list)
    return [s["cmd"] for s in steps]


def test_default_demo_is_the_cli_demo(entry: ModuleType, tmp_path: Path) -> None:
    r = entry.run_demo(str(tmp_path), 0, 1.0, 0.1)
    assert _cmds(r) == ["ask-or-act demo"]
    assert r["steps"][0]["code"] == 0
    assert "Accuracy 82.3%" in r["steps"][0]["output"]
    assert demo.TITLE in r["report"]
    assert r["csv"].count("\n") == demo.N_LABELLED + demo.N_NEW + 1
    # Run again: a fresh folder each time, never ask-or-act-demo-2.
    entry.run_demo(str(tmp_path), 0, 1.0, 0.1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ask-or-act-demo"]


def test_knob_seed_and_alpha_are_real_cli_flags(entry: ModuleType, tmp_path: Path) -> None:
    r = entry.run_demo(str(tmp_path), 7, 0.0, 0.05)
    data = "ask-or-act-demo/support-tickets.csv"
    assert _cmds(r) == [
        "ask-or-act demo --seed 7 --overconfidence 0",
        f"ask-or-act thresholds {data} --alpha 0.05",
        f"ask-or-act report {data} --alpha 0.05 --title '{demo.TITLE}' "
        "-o ask-or-act-demo/report.html",
    ]
    assert all(s["code"] == 0 for s in r["steps"])
    assert "α = 0.05" in r["report"]


def test_own_file(entry: ModuleType, tmp_path: Path) -> None:
    rows = ["id,prediction,confidence,human_label"]
    rows += [f"r{i},a,{0.5 + (i % 50) / 100:.2f},{'a' if i % 4 else 'b'}" for i in range(400)]
    data = ("\n".join(rows) + "\n").encode()

    class JsBytes:  # what Pyodide passes for the page's Uint8Array
        def to_bytes(self) -> bytes:
            return data

    for payload in (data, JsBytes()):
        r = entry.run_file(str(tmp_path), "../../my model (v2).CSV", payload, 0.1)
        path = "your-file/my_model_v2.csv"
        assert _cmds(r) == [
            f"ask-or-act check {path}",
            f"ask-or-act thresholds {path}",
            f"ask-or-act metrics {path}",
            f"ask-or-act report {path} -o your-file/report.html",
        ]
        assert r["report"] is not None
        assert r["csv"] is None
    assert not (tmp_path.parent / "my model (v2).CSV").exists()


def test_a_bad_file_stops_after_check(entry: ModuleType, tmp_path: Path) -> None:
    r = entry.run_file(str(tmp_path), "x.csv", b"id,prediction\n1,a\n", 0.1)
    assert _cmds(r) == ["ask-or-act check your-file/x.csv"]
    assert r["steps"][0]["code"] == 6
    assert r["report"] is None


@pytest.mark.parametrize(
    ("name", "safe"),
    [
        ("../../etc/passwd.csv", "passwd.csv"),
        ("C:\\Users\\me\\preds.TSV", "preds.tsv"),
        ("my model (v2).jsonl", "my_model_v2.jsonl"),
        ("___.csv", "predictions.csv"),
    ],
)
def test_safe_name(entry: ModuleType, name: str, safe: str) -> None:
    assert entry.safe_name(name) == safe


@pytest.mark.parametrize("name", ["notes.txt", "data", ".csv", "x.csv.exe"])
def test_safe_name_refuses_other_files(entry: ModuleType, name: str) -> None:
    with pytest.raises(ValueError, match=r"\.csv, \.tsv or \.jsonl"):
        entry.safe_name(name)


def _csp() -> dict[str, list[str]]:
    html = (PLAY / "index.html").read_text()
    m = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', html)
    assert m
    out = {}
    for part in m.group(1).split(";"):
        name, *values = part.split()
        out[name] = values
    return out


def test_csp_allows_the_report_script_by_hash_and_nothing_inline() -> None:
    template = (ROOT / "src/ask_or_act/report/template.html").read_text()
    scripts = re.findall(r"<script>(.*?)</script>", template, re.S)
    assert len(scripts) == 1
    digest = base64.b64encode(hashlib.sha256(scripts[0].encode()).digest()).decode()
    csp = _csp()
    assert f"'sha256-{digest}'" in csp["script-src"]  # else the report's toggle is blocked
    assert "'unsafe-inline'" not in csp["script-src"]
    assert "'unsafe-eval'" not in csp["script-src"]
    assert csp["default-src"] == ["'none'"]
    assert csp["worker-src"] == ["blob:"]
    assert "<script>" not in (PLAY / "index.html").read_text()  # the page's own code is external


def test_one_pinned_pyodide_everywhere() -> None:
    app = (PLAY / "app.js").read_text()
    (url,) = re.findall(r'const PYODIDE = "([^"]+)";', app)
    assert re.fullmatch(r"https://cdn\.jsdelivr\.net/pyodide/v\d+\.\d+\.\d+/full/", url)
    csp = _csp()
    assert url in csp["script-src"]
    assert url in csp["connect-src"]
    version = url.split("/")[4].removeprefix("v")
    assert f"Pyodide {version}" in app
    assert not re.search(r"pyodide@|pyodide/v(?!" + re.escape(version) + ")", app)


def test_the_pinned_wheel_is_allowed_and_well_formed() -> None:
    pin = json.loads((PLAY / "wheel.json").read_text())
    assert set(pin) == {"version", "url", "sha256"}
    assert re.fullmatch(r"[0-9a-f]{64}", pin["sha256"])
    url = urlparse(pin["url"])
    assert url.scheme == "https"
    assert url.netloc in ("test-files.pythonhosted.org", "files.pythonhosted.org")
    assert url.path.endswith(f"/ask_or_act-{pin['version']}-py3-none-any.whl")
    assert f"https://{url.netloc}/" in _csp()["connect-src"]


def test_connect_src_is_only_what_the_page_needs() -> None:
    assert set(_csp()["connect-src"]) == {
        "'self'",
        "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/",
        "https://test-files.pythonhosted.org/",
        "https://files.pythonhosted.org/",
    }
