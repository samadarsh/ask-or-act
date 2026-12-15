# Changelog

The release history of the `ask-or-act` package, in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
format; versions follow [Semantic Versioning](https://semver.org/).
This is not the *decision* changelog that `ask-or-act gate` and `ask-or-act changelog`
keep for your own model changes (see [docs/gate.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/gate.md)).

## [Unreleased]

### Fixed

- `check`: when some confidences are invalid (empty, not a number or out of range), the
  constant- and few-confidence warnings now say "every valid confidence …" and how many
  rows they left out, instead of contradicting the error about those rows.
- `check`: "confidence is empty in 1 row that has a prediction" (was "that have").
- Development: a plain `uv sync` installs the optional extras the tests and mypy need
  (httpx, huggingface-hub); before, only `uv sync --all-extras` did.

## [1.0.1] - 2026-12-07

### Changed

- `thresholds`: when the overall error rate already meets α, the answer is "Act on
  every decision" with that error rate, instead of "Act when confidence ≥ 0".
- `compare` and `gate`: two files with the same name (`v1/preds.csv`, `v2/preds.csv`)
  are labelled by the shortest parent path that tells them apart, instead of
  "preds (A)" and "preds (B)". The JSON `names` of `compare` and `gate` carry the same
  labels: the values change, the schema doesn't.
- The distinct-confidence counts say which rows they count: `check` "in all rows",
  `metrics` "in the test half" (or "in all labelled rows" with `--all`).
- Unlabelled rows: `check` keeps the full explanation; the other commands print one short
  line per file.
- `ask-or-act --help` lists the commands in two groups: "Your predictions" and
  "Benchmark tooling".
- `gate`: a check whose whole interval is on the better side reads "better", not "within
  the tolerance". The verdict (pass) and the JSON fields are unchanged.

### Documentation

- README, Install: `uv tool install` first (uv fetches Python 3.12+ itself); with pip,
  "No matching distribution found" means the Python is too old.
- The Action pin: `453b52f` is the 1.0.0 version commit, and the `v1.0.0` tag is on the
  next commit, which changes only docs and tests. docs/gate.md shows how to check it.
- docs/guarantees.md: the 1 − δ is over calibration samples, including those that
  certify nothing, so a borderline model's certificate is weaker than it suggests.
- docs/results-interpretation.md: results.md was produced at the `analysis-v1` tag
  (182cde3) and committed in 980c360.

## [1.0.0] - 2026-12-06

The first release. Release candidates 1.0.0rc1–rc3 went to TestPyPI only.

### Added

- **Your own predictions files** (CSV, TSV or JSONL; one row per decision with id,
  prediction, confidence and human label):
  - `check` validates a file and explains every problem it finds.
  - `thresholds` recommends act / ask / escalate thresholds with a finite-sample
    guarantee: fixed-sequence testing (Trust or Escalate, arXiv 2407.18370) with a
    pre-registered grid, and a minimum-abstention feasibility floor (Kotte, arXiv
    2606.29054) that says up front when a target risk is unreachable.
  - `metrics` reports accuracy, calibration (ECE, Brier, reliability), selective
    prediction (stepwise risk–coverage) and agreement (Cohen's κ), each with a seeded
    bootstrap confidence interval, on a held-out test half by default.
  - `compare` runs paired tests on the same ids: exact McNemar for accuracy, a
    centered paired bootstrap for the rest, Holm-corrected. Calibration is compared by
    excess ECE (ECE minus each model's noise floor); the ACE views (arXiv 2606.30814)
    are diagnostics.
  - `report` writes one self-contained HTML page for one to three files.
  - `demo` writes an example file and report, so there is something to look at first;
    `--overconfidence` and `--seed` change the simulated model.
- **A browser playground** (`playground/`, on GitHub Pages): the real package running
  in the visitor's browser with Pyodide, on the demo data or their own file. No server.
- **A CI gate** (`gate`, and a GitHub Action in `action.yml`) that fails only when a
  new model is worse than the baseline beyond noise, and a **decision changelog**
  (`changelog`) that records the expected effect of a change before the run.
- **Benchmark tooling:** a `Decider` protocol with a cached, budgeted, rate-limited
  runner; adapters for a decision model (the Gemini Decisions API) and prompted LLMs
  (Gemini, OpenAI, Groq); a majority-class baseline; verbalized, logprob and
  self-consistency confidence signals; a classic ML baseline; judge mode for LLM-as-a-judge against human labels (MT-Bench); and the
  `run`, `study`, `data`, `judge` and `audit-redaction` commands.

### Changed since 1.0.0rc2 (for release-candidate testers)

- `gate`'s calibration check and `compare`'s calibration verdict use the excess-ECE
  gap instead of the ACE DA view. DA penalises a more accurate model even when both are
  perfectly calibrated, so the gate could fail an improvement: 23% of the time in the
  simulation with a calibration tolerance of 0 (docs/gate-simulation.md). Raw ECE is
  no longer in `compare`'s test family.
- **JSON schemas `ask-or-act/compare/v2` and `ask-or-act/gate/v2`** (other commands stay
  at v1):
  - `compare`: `tests.excess_ece` and `paired.excess_ece` (raw ECE, floors, interval)
    replace `tests.ece_width` and `tests.ece_mass`; `ace` has `role: "diagnostic"` and
    a `caveat` instead of `recommended`.
  - `gate`: the calibration check's `new`, `baseline` and `diff` are excess ECE, not DA
    ECE. A new `detail` field holds the measure, the raw ECEs and the noise floors, and
    changelog entries copy it.
  - The changelog schema stays `ask-or-act/changelog/v1`, so existing logs still read.
    An entry without `observed.calibration.detail` is treated as measure `ace_da
    (before rc3)` and never compared with excess-ECE entries. `changelog` prints
    "calibration measure changed" between the two, and a rerun of an old entry records
    `measure_changed` instead of a comparison.
- In strict mode, an inconclusive check now says it is a sample-size limit, not a bug,
  and what to do (more rows, wider tolerances, or strict mode off) next to the rows
  needed.
- Since 1.0.0rc3 the package is unchanged. The repository adds the benchmark study's
  results ([docs/results.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/results.md),
  [docs/results-interpretation.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/results-interpretation.md))
  and a Results section in the README.

[1.0.1]: https://github.com/samadarsh/ask-or-act/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/samadarsh/ask-or-act/releases/tag/v1.0.0
