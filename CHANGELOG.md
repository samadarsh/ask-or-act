# Changelog

The release history of the `ask-or-act` package, in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
format; versions follow [Semantic Versioning](https://semver.org/).
This is not the *decision* changelog that `ask-or-act gate` and `ask-or-act changelog`
keep for your own model changes (see [docs/gate.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/gate.md)).

## [1.0.0] - unreleased

The first release. It will be tagged once the benchmark study's results are in;
`1.0.0rc1` and later release candidates go to TestPyPI only.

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
    centered paired bootstrap for the rest, Holm-corrected, plus accuracy-controlled
    calibration views (ACE, arXiv 2606.30814).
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

[1.0.0]: https://github.com/samadarsh/ask-or-act/releases/tag/v1.0.0
