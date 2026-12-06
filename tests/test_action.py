"""Static checks on the GitHub Action and the workflows that use it. No network.

They hold the security rules the Action promises (action.yml's header): actions
pinned to full commit SHAs, no `${{ }}` expanded inside a shell script (script
injection), no pull_request_target, never contents: write.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
FILES = [
    ROOT / "action.yml",
    ROOT / ".github" / "workflows" / "gate.yml",
    ROOT / ".github" / "workflows" / "ci.yml",
    ROOT / ".github" / "workflows" / "release.yml",
    ROOT / ".github" / "workflows" / "pages.yml",
    ROOT / "examples" / "github" / "gate.yml",
]


def scripts(text: str) -> list[str]:
    """The body of every `run:` step, block (`run: |`) or one-line."""
    out: list[str] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)(?:- )?run: ?(.*)$", line)
        if not m:
            continue
        if m.group(2).strip() not in ("|", ">", "|-", ">-"):
            out.append(m.group(2))
            continue
        indent = len(m.group(1))
        body = []
        for nxt in lines[i + 1 :]:
            if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= indent:
                break
            body.append(nxt)
        out.append("\n".join(body))
    return out


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_expression_inside_a_script(path: Path) -> None:
    for body in scripts(path.read_text()):
        assert "${{" not in body, f"pass it through env: instead\n{body}"


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_actions_are_pinned_to_a_commit(path: Path) -> None:
    for ref in re.findall(r"^\s*(?:- )?uses:\s*(\S+)", path.read_text(), re.MULTILINE):
        if ref == "./":
            continue
        assert re.fullmatch(r"[0-9a-f]{40}", ref.partition("@")[2]), ref


# The 1.0.0 commit that users' snippets pin. The release tag sits on the commit after
# it (a commit can't contain its own SHA); docs/release.md, "The release".
ACTION_PIN = "453b52f073e66f6a1cb57560f4f229441ee7ee79"


@pytest.mark.parametrize(
    "path",
    [ROOT / "README.md", ROOT / "docs" / "gate.md", ROOT / "examples" / "github" / "gate.yml"],
    ids=lambda p: str(p.relative_to(ROOT)),
)
def test_every_snippet_pins_the_same_release_commit(path: Path) -> None:
    refs = re.findall(r"uses:\s*samadarsh/ask-or-act@(\S+)", path.read_text())
    assert refs == [ACTION_PIN]


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_write_to_contents_and_no_pull_request_target(path: Path) -> None:
    text = "\n".join(line.split("#")[0] for line in path.read_text().splitlines())
    assert "pull_request_target" not in text
    assert not re.search(r"contents:\s*write", text)


def test_the_comment_skips_forks_and_edits_its_own_comment() -> None:
    from ask_or_act.gate_markdown import MARKER

    text = (ROOT / "action.yml").read_text()
    assert "github.event.pull_request.head.repo.full_name == github.repository" in text
    assert f'startswith("{MARKER}")' in text
    assert "--no-record" in text  # CI never appends to the changelog


RELEASE = ROOT / ".github" / "workflows" / "release.yml"


def jobs(text: str) -> dict[str, str]:
    """Each job's block of lines under `jobs:` (job names are indented two spaces)."""
    body = text.split("\njobs:\n", 1)[1]
    out: dict[str, str] = {}
    name = None
    for line in body.splitlines():
        m = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if m:
            name = m.group(1)
            out[name] = ""
        elif name:
            out[name] += line + "\n"
    return out


def test_release_publishes_by_trusted_publishing_only() -> None:
    text = RELEASE.read_text()
    code = "\n".join(line.split("#")[0] for line in text.splitlines())
    assert re.search(r"^permissions:\n  contents: read\n", text, re.MULTILINE)
    assert "secrets." not in code
    assert "password:" not in code
    assert "on:\n  push:\n    tags:" in text  # tags only: no branch or PR can publish
    for name, block in jobs(text).items():
        publishes = "pypa/gh-action-pypi-publish@" in block
        assert publishes == ("id-token: write" in block), name  # OIDC only where it uploads
        if publishes:
            # Each upload waits in a protected environment for the author's approval.
            assert re.search(r"environment:\n\s+name: (testpypi|pypi)\n", block), name


def test_release_order_and_rc_guard() -> None:
    j = jobs(RELEASE.read_text())
    assert list(j) == ["build", "smoke", "testpypi", "testpypi-smoke", "pypi"]
    assert "needs: build" in j["smoke"]
    assert "needs: smoke" in j["testpypi"]
    assert "needs: testpypi\n" in j["testpypi-smoke"]
    assert "needs: testpypi-smoke" in j["pypi"]
    assert "if: ${{ !contains(github.ref_name, 'rc') }}" in j["pypi"]
    assert "repository-url: https://test.pypi.org/legacy/" in j["testpypi"]
    assert "repository-url" not in j["pypi"]
    assert "name: pypi\n" in j["pypi"]
    assert "name: testpypi\n" in j["testpypi"]


def test_release_checkouts_keep_no_credentials() -> None:
    blocks = RELEASE.read_text().split("actions/checkout@")[1:]
    assert blocks
    for block in blocks:
        assert "persist-credentials: false" in block.split("- uses:")[0]


def test_release_installs_from_testpypi_without_its_dependencies() -> None:
    smoke = jobs(RELEASE.read_text())["testpypi-smoke"]
    assert "--no-deps" in smoke
    assert "--index-url https://test.pypi.org/simple/" in smoke
    assert "smoke_installed.py" in smoke
    assert "diff built.txt served.txt" in smoke


def test_pages_deploys_only_after_the_browser_check() -> None:
    j = jobs((ROOT / ".github" / "workflows" / "pages.yml").read_text())
    assert list(j) == ["build", "browser", "deploy"]
    assert "needs: [build, browser]" in j["deploy"]
    for name, block in j.items():
        # Only the deploy job may write to Pages or ask for an OIDC token.
        assert ("pages: write" in block) == (name == "deploy"), name
        assert ("id-token: write" in block) == (name == "deploy"), name
    assert "sha256sum -c" in j["build"]
    assert "check_playground.py" in j["browser"]
