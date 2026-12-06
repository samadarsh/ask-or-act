# Releasing ask-or-act

`.github/workflows/release.yml` runs when a `v*` tag is pushed:

| job | what it does |
|---|---|
| `build` | checks that the tag is `v` + pyproject's version and is on `main`; builds the sdist and wheel once |
| `smoke` | installs each built file (wheel, sdist) into a fresh environment on Python 3.12, 3.13, 3.14 and runs `scripts/smoke_installed.py` |
| `testpypi` | uploads to TestPyPI; waits for approval in the `testpypi` environment |
| `testpypi-smoke` | installs ask-or-act from TestPyPI only (dependencies from PyPI), smoke-tests it, and checks TestPyPI serves byte-identical files |
| `pypi` | not for `rc` tags. Uploads the same files to PyPI; waits for approval in the `pypi` environment |

Uploads use **trusted publishing** (OIDC): no API token exists anywhere. The index
trusts this workflow file, in this repository, running in the named environment.
`tests/test_action.py` holds the workflow's security rules.

`scripts/smoke_installed.py` checks an installed package: the version, that every
module imports and the study-only modules are absent, `--help` on every command and
subcommand (found by walking the real parser), and the file workflow end to end.
Run it locally on a built wheel:

```sh
uv build --out-dir /tmp/dist
uv venv /tmp/venv && uv pip install --python /tmp/venv/bin/python /tmp/dist/*.whl
cd "$(mktemp -d)" && /tmp/venv/bin/python -I ~/Developer/ask-or-act/scripts/smoke_installed.py "$(cd ~/Developer/ask-or-act && uv version --short)"
```

## One-time setup (the author)

1. **GitHub environments** (Settings → Environments): create `testpypi` and `pypi`. For
   each, add yourself under *Required reviewers* and limit *Deployment branches and
   tags* to the tag pattern `v*`.
2. **Pending trusted publishers.** The project doesn't exist yet on either index, so
   add a *pending* publisher (Account → Publishing → "Add a new pending publisher" →
   GitHub). TestPyPI and PyPI are separate accounts and need one each:

   | field | TestPyPI (test.pypi.org) | PyPI (pypi.org) |
   |---|---|---|
   | PyPI Project Name | `ask-or-act` | `ask-or-act` |
   | Owner | `samadarsh` | `samadarsh` |
   | Repository name | `ask-or-act` | `ask-or-act` |
   | Workflow name | `release.yml` | `release.yml` |
   | Environment name | `testpypi` | `pypi` |

   The first successful upload turns a pending publisher into the project's normal
   trusted publisher.

## A release candidate (the TestPyPI dry run)

1. On `main`, with CI green: pyproject `version = "1.0.0rcN"`, `uv lock`, commit, push.
2. `git tag -a v1.0.0rcN -m "1.0.0rcN" && git push origin v1.0.0rcN`.
3. Approve the `testpypi` deployment when the smoke jobs pass. `pypi` is skipped.

TestPyPI never accepts the same version twice: a fix is a new `rcN+1`.

## The playground

`playground/` is a static page: Pyodide (pinned, from jsDelivr) runs the published
ask-or-act wheel in the visitor's browser. `playground/wheel.json` pins that wheel by
URL and sha256; the page checks the hash before installing it. To move the pin to a
newly published version:

```sh
uv run python scripts/playground_wheel.py 1.0.0rc2 --index testpypi   # or --index pypi
```

`.github/workflows/pages.yml` deploys it when `playground/` changes on `main`: it
checks the wheel's hash, drives the page in headless Chromium
(`scripts/check_playground.py`), and only then deploys. One-time setup: Settings →
Pages → Source: *GitHub Actions*.

## The release (M8d, after the study results)

The Action snippets (README.md, docs/gate.md, examples/github/gate.yml) pin a full
commit SHA. A commit can't contain its own SHA, so a release is two commits on `main`
and the tag goes on the second:

1. **V, "Version X.Y.Z":** pyproject `version`, `uv lock`, the CHANGELOG entry with
   the tag's UTC date. Run lint, format, mypy and pytest; push; wait for CI.
2. **S, "Action snippets: pin to the X.Y.Z commit":** the three snippets and
   `ACTION_PIN` in `tests/test_action.py` become V's full SHA. Push; wait for CI.
   - `git diff --stat V S` must touch docs and tests only. The Action installs from
     its own checkout (`uv sync --project "$ACTION_PATH" --locked`), so pinning V
     runs exactly the released `action.yml`, `uv.lock` and `src/`.
   - The tag goes on S so that the README PyPI shows (frozen per version) has the
     real pin.
3. **Tag S:** `git tag -a vX.Y.Z -m "X.Y.Z" && git push origin vX.Y.Z`. Approve
   `testpypi`; then, after `testpypi-smoke` passes and the TestPyPI install, smoke
   test and project page are checked by hand, approve `pypi`.
   - Approve pypi only after the pre-PyPI report (TestPyPI install, smoke test,
     TestPyPI page).
4. **After:** install from PyPI into a fresh environment and run
   `scripts/smoke_installed.py`; pin the playground with
   `scripts/playground_wheel.py X.Y.Z --index pypi`; write the GitHub Release from
   the CHANGELOG entry.

A PyPI version can never be uploaded twice. If anything fails after the TestPyPI
upload, the fix is the next patch version, with a new V and S.
