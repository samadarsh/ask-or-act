"""Packaging rules (pyproject.toml), checked on the source tree. No network, no build.

The wheel leaves out the M7 study analysis (`wheel-exclude`). That is only safe if no
module that *is* shipped imports an excluded one, eagerly or lazily inside a function,
so this reads every shipped module's syntax tree, not just its top-level imports.
scripts/smoke_installed.py checks the same on a real installed wheel.
"""

import ast
import importlib.util
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC = ROOT / "src"
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
EXCLUDE: list[str] = PYPROJECT["tool"]["uv"]["build-backend"]["wheel-exclude"]
EXCLUDED_MODULES = {p.removesuffix(".py").replace("/", ".") for p in EXCLUDE}


def _module(path: Path) -> str:
    parts = path.relative_to(SRC).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _shipped() -> list[Path]:
    return sorted(
        p
        for p in (SRC / "ask_or_act").rglob("*.py")
        if p.relative_to(SRC).as_posix() not in EXCLUDE
    )


def _imports(path: Path) -> set[str]:
    """Every module a file imports, as absolute names, at any depth in the file."""
    package = _module(path) if path.name == "__init__.py" else _module(path).rpartition(".")[0]
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = importlib.util.resolve_name("." * node.level + base, package)
            out.add(base)
            out |= {f"{base}.{a.name}" for a in node.names}  # `from pkg import module`
    return out


def test_the_excluded_files_exist() -> None:
    # A rename would otherwise ship the module under its new name without anyone noticing.
    assert EXCLUDE
    for rel in EXCLUDE:
        assert (SRC / rel).is_file(), rel


def test_no_shipped_module_imports_an_excluded_one() -> None:
    shipped = _shipped()
    assert len(shipped) > 50  # the walk found the package
    for path in shipped:
        bad = _imports(path) & EXCLUDED_MODULES
        assert not bad, f"{path.relative_to(ROOT)} imports {sorted(bad)}"
        # Also no dynamic import by name (importlib.import_module("...")).
        text = path.read_text()
        for name in EXCLUDED_MODULES:
            assert name.rpartition(".")[2] not in text, f"{path.relative_to(ROOT)} names {name}"


def test_the_smoke_script_checks_the_same_exclusions() -> None:
    script = (ROOT / "scripts" / "smoke_installed.py").read_text()
    for name in EXCLUDED_MODULES:
        assert f'"{name}"' in script


def test_metadata() -> None:
    project = PYPROJECT["project"]
    assert project["authors"] == [{"name": "Sam Adarsh"}]  # no email, by request
    assert not any(c.startswith("License ::") for c in project["classifiers"])  # PEP 639
    assert project["license"] == "MIT"
    for url in project["urls"].values():
        assert url.startswith("https://github.com/samadarsh/ask-or-act")


REPO = "https://github.com/samadarsh/ask-or-act/blob/main/"


def test_readme_links_are_absolute_and_point_at_real_files() -> None:
    # The README is the PyPI project page, where a relative link leads nowhere.
    links = re.findall(r"\]\(([^)\s]+)\)", (ROOT / "README.md").read_text())
    assert links
    for link in links:
        assert link.startswith("https://"), link
        if link.startswith(REPO):
            path = link.removeprefix(REPO).split("#")[0]
            assert (ROOT / path).is_file(), link
