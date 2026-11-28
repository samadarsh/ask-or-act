"""Browser check of the playground (M8b): load it in headless Chromium and drive it.

    python -m http.server -d SITE 8765 &        # SITE = playground/ + wheel.json + wheel
    uv run --no-project --with playwright==1.65.2 python scripts/check_playground.py \\
        http://127.0.0.1:8765/ [--screenshots DIR]

Needs the network for Pyodide (jsDelivr) and, unless the wheel is served locally,
TestPyPI or PyPI's file host. It checks that:

1. Python starts and the demo runs, with no console errors or CSP violations;
2. the report renders in its frame, theme toggle script included (not blocked);
3. the overconfidence knob changes the calibration verdict, not the accuracy;
4. the α slider re-runs `thresholds --alpha`;
5. a visitor's own file runs through check, thresholds, metrics and report;
6. the worker cannot reach any other host (the CSP's connect-src).
"""

import argparse
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import ConsoleMessage, Page, expect, sync_playwright

START = 180_000  # ms: first load downloads Pyodide and numpy
STEP = 60_000


def renders(page: Page) -> int:
    return int(page.locator("#out").get_attribute("data-renders") or 0)


def wait_new(page: Page, before: int, timeout: int = STEP) -> tuple[str, list[str]]:
    """Wait until the page shows a result newer than render number ``before``; return
    the terminal text and its command lines."""
    out = page.locator("#out")
    try:
        page.wait_for_function(
            "n => Number(document.getElementById('out').dataset.renders || 0) > n",
            arg=before,
            timeout=timeout,
        )
        # A request may have been queued behind the one that just finished.
        expect(page.locator("#status")).to_contain_text("Done in", timeout=timeout)
    except Exception:
        print("status at failure:", page.locator("#status").inner_text(), file=sys.stderr)
        raise
    return out.inner_text(), [c.strip() for c in out.locator(".cmd").all_inner_texts()]


def set_range(page: Page, selector: str, value: str) -> None:
    page.eval_on_selector(
        selector,
        "(el, v) => { el.value = v; el.dispatchEvent(new Event('input', {bubbles: true})); }",
        value,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--screenshots", type=Path)
    args = ap.parse_args()
    problems: list[str] = []

    def on_console(msg: ConsoleMessage) -> None:
        if msg.type == "error":
            problems.append(f"console error: {msg.text}")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.on("console", on_console)
        page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
        page.goto(args.url)

        text, cmds = wait_new(page, 0, START)
        assert cmds == ["ask-or-act demo"], cmds
        assert "Accuracy 82.3%" in text, text
        assert "overstates accuracy" in text, text
        print("ok  Python started; demo ran:", page.locator("#status").inner_text())
        print("   ", page.locator("#versions").inner_text())

        frame = page.frame_locator("#frame")
        expect(frame.locator("body")).to_contain_text("ask-or-act demo", timeout=STEP)
        # The theme toggle is the report's only script; if CSP blocked it, a click
        # wouldn't set data-theme.
        frame.locator("#theme").click()
        expect(frame.locator("html")).to_have_attribute("data-theme", "dark")
        print("ok  report rendered; its script ran under the page's CSP")
        if args.screenshots:
            args.screenshots.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=args.screenshots / "default.png", full_page=True)

        n = renders(page)
        set_range(page, "#k", "0")
        text, cmds = wait_new(page, n)
        assert cmds == ["ask-or-act demo --overconfidence 0"], cmds
        assert "no clear miscalibration" in text, text
        assert "Accuracy 82.3%" in text, text
        n = renders(page)
        set_range(page, "#k", "3")
        text, cmds = wait_new(page, n)
        assert cmds == ["ask-or-act demo --overconfidence 3"], cmds
        assert "overstates accuracy" in text, text
        print("ok  overconfidence 0 -> no warning; 3 -> warning; accuracy unchanged")

        n = renders(page)
        set_range(page, "#alpha", "0.05")
        text, cmds = wait_new(page, n)
        assert cmds[1] == "ask-or-act thresholds ask-or-act-demo/support-tickets.csv --alpha 0.05"
        assert cmds[2].startswith("ask-or-act report ask-or-act-demo/support-tickets.csv --alpha")
        print("ok  α slider re-runs thresholds and report at α = 0.05")
        if args.screenshots:
            page.screenshot(path=args.screenshots / "k3-alpha05.png", full_page=True)

        with tempfile.TemporaryDirectory() as tmp:
            own = Path(tmp) / "my model (v2).csv"
            rows = ["id,prediction,confidence,human_label"]
            rows += [
                f"r{i},{'a' if i % 3 else 'b'},{0.5 + (i % 50) / 100:.2f},{'a' if i % 4 else 'b'}"
                for i in range(400)
            ]
            own.write_text("\n".join(rows) + "\n")
            n = renders(page)
            page.set_input_files("#file", str(own))
            text, cmds = wait_new(page, n)
        assert [c.split()[1] for c in cmds] == ["check", "thresholds", "metrics", "report"], cmds
        assert all("your-file/my_model_v2.csv" in c for c in cmds), cmds
        expect(page.frame_locator("#frame").locator("body")).to_contain_text("my_model_v2")
        print("ok  own file: check, thresholds, metrics, report")

        blocked = page.evaluate(
            """() => new Promise((resolve) => {
                const w = new Worker(URL.createObjectURL(new Blob([
                  "fetch('https://example.com/').then(() => postMessage('reached'),"
                  + " () => postMessage('blocked'))"], {type: 'text/javascript'})));
                w.onmessage = (e) => resolve(e.data);
            })"""
        )
        assert blocked == "blocked", blocked
        print("ok  a blob worker can't reach other hosts (CSP connect-src)")
        problems = [p for p in problems if "example.com" not in p]  # the probe above
        if args.screenshots:
            page.set_viewport_size({"width": 390, "height": 844})
            page.screenshot(path=args.screenshots / "phone.png", full_page=True)
        browser.close()

    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print("ok  no console errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
