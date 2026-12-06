# ask-or-act

[![CI](https://github.com/samadarsh/ask-or-act/actions/workflows/ci.yml/badge.svg)](https://github.com/samadarsh/ask-or-act/actions/workflows/ci.yml)

**Tells you when an AI's decisions can be trusted, and when to escalate to a human.**

AI systems make many small, consequential decisions: which team a ticket goes to,
whether a message is safe, which of two answers is better, whether an agent should
*act*, *ask* a clarifying question, or *escalate*. `ask-or-act` takes a file of those
decisions with the model's confidence and a human label, and tells you:

- **how good the decisions are:** accuracy, calibration (ECE, Brier, reliability
  diagrams), selective prediction (risk–coverage) and agreement with humans (Cohen's κ),
  each with a bootstrap confidence interval;
- **when to act without a human:** a confidence threshold that comes with a
  finite-sample guarantee on the error rate, or a plain statement that your target
  can't be met;
- **whether a change made things worse:** paired tests of two models on the same ids,
  and a CI gate that fails only when the difference is beyond noise.

**[Try it in your browser](https://samadarsh.github.io/ask-or-act/)**: the real package
runs in the page with Pyodide, on example data or your own file. Nothing is uploaded.

> 1.0.0 is on PyPI; the study results are below.

## Install

```sh
uv tool install ask-or-act   # uv fetches Python 3.12+ itself if you don't have it
ask-or-act demo
```

Or with pip:

```sh
pip install ask-or-act
```

pip needs Python 3.12+; if pip says "No matching distribution found", your Python is too
old. The only required dependency is numpy.

## Bring your own predictions

Give it a CSV, TSV or JSONL file with one row per decision: `id`, `prediction`,
`confidence` (the model's probability that its answer is right) and `human_label`.
Optionally add `options`, `split` and `group`.

New here? `ask-or-act demo` writes a synthetic example file (an overconfident
support-ticket router; no text, no download) and its HTML report into a new folder in
about a second, and prints what the other commands say about it.
`--overconfidence -1…3` changes how miscalibrated the simulated model is.

```sh
ask-or-act demo                         # example data + report in ./ask-or-act-demo/
ask-or-act check preds.csv              # is the file usable, and what does it support?
ask-or-act thresholds preds.csv         # act above what confidence? (with a guarantee)
ask-or-act metrics preds.csv            # accuracy, calibration, ranking, with 95% CIs
ask-or-act compare a.csv b.csv          # is B better than A? paired tests, same ids
ask-or-act report preds.csv -o r.html   # one HTML page: summary, charts, thresholds
```

- **`check`** reports every problem at once, with line numbers and the flag that fixes
  it. For example, it suggests `--confidence-scale percent` for 0–100 scores, and
  `--confidence-of positive` for P(positive class).
- **`thresholds`** uses fixed-sequence testing from Trust or Escalate
  ([arXiv 2407.18370](https://arxiv.org/abs/2407.18370)) on a calibration half and
  reports the result on a held-out test half. It also gives a minimum-abstention floor
  ([arXiv 2606.29054](https://arxiv.org/abs/2606.29054)): when the target risk can't be
  reached without abstaining at least some fraction of the time, it says so up front.
- **`compare`** uses exact McNemar for accuracy and a centered paired bootstrap for
  the rest, Holm-corrected. Calibration is compared by **excess ECE**: each model's ECE
  minus its noise floor, the ECE a perfectly calibrated model with the same confidences
  would score at that n. Raw ECE is biased upward on finite samples, by different
  amounts for different models, so it isn't tested. The ACE views
  ([arXiv 2606.30814](https://arxiv.org/abs/2606.30814)) are shown as diagnostics only:
  when accuracies differ they move with the accuracy gap, even for two perfectly
  calibrated models.

Every command prints a short summary, or one JSON document with `--json`. The same
functions are a Python API:

```python
import ask_or_act as aoa

th = aoa.find_thresholds("preds.csv", alpha=0.10, delta=0.10)
print(th.summary())  # "Act when confidence ≥ 0.87; ask a human below. ..."
```

[docs/cli-design.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/cli-design.md)
has the full design, and
[docs/guarantees.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/guarantees.md)
states exactly what the guarantee promises and assumes.

**Runs locally.** The analysis commands (`check`, `thresholds`, `metrics`, `compare`,
`report`, `demo`, `gate`, `changelog`) make no network connections and send no
telemetry, and the report page loads nothing from elsewhere. A test enforces this.
Only `run` calls model APIs, and only after you approve the cost.

## Gate CI on your AI's decisions

`ask-or-act gate` compares a new predictions file with a baseline on the same ids. It
exits 1 only when the new file is **worse by more than a tolerance, beyond noise**:

- accuracy (Tango's score test);
- calibration (the excess-ECE gap, so a more accurate model isn't penalised);
- coverage at your target risk;
- whether the guarantee still holds.

```sh
ask-or-act gate new.csv --baseline eval/baseline.csv --expect "accuracy +0 to +2 points"
ask-or-act changelog --last 5      # what changed, what you expected, what happened
```

- **Tolerances** default to 1 point of accuracy, 0.02 of calibration and 5 points of
  coverage. The policy lives in `ask-or-act.toml`, next to your code.
- **The false-FAIL rate is measured.** When nothing changed it is at most 5%, and 1.0%
  in a simulation with the defaults
  ([docs/gate-simulation.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/gate-simulation.md)).
- **The decision changelog** records the expected effect *before* the run and checks it
  against what happened. Reruns don't get a second guess.
- **On GitHub,** a composite Action comments the result on the pull request:

```yaml
# the 1.0.0 version commit; the v1.0.0 tag is on the next commit, which changes only
# docs and tests (a commit can't contain its own SHA). Always a full SHA, never a tag.
- uses: samadarsh/ask-or-act@453b52f073e66f6a1cb57560f4f229441ee7ee79
  with:
    new: predictions.csv
```

[docs/gate.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/gate.md) covers
what the gate promises and how to set up CI. A full workflow to copy is in
[examples/github/gate.yml](https://github.com/samadarsh/ask-or-act/blob/main/examples/github/gate.yml).

## Benchmark study

The repository also runs and evaluates models itself (`ask-or-act run`, `study`,
`judge`). The 1.0 study used four open-weight LLMs on Groq's free tier (gpt-oss-120b,
gpt-oss-20b, gpt-oss-safeguard-20b and qwen3.8-27b), a classic ML baseline (TF-IDF +
logistic regression; answer lengths on MT-Bench) and a majority baseline, on three
tasks:

- **Banking77:** routing a banking query to one of 77 intents;
- **Aegis 2.0:** safe / unsafe content classification, human-labelled rows only (the
  repository never shows its text, only ids);
- **MT-Bench human judgments:** LLM-as-a-judge, against expert votes.

Confidence comes from verbalized scores and from self-consistency over 3 samples. The
questions, tests, multiple-comparison corrections and targets were pre-registered
before the main analysis; the few exceptions are disclosed in
[docs/analysis-plan.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/analysis-plan.md).
How the study ran is in
[docs/study.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/study.md).

### Results

The unedited analysis output is
[docs/results.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/results.md).
What it means, with every figure linked to its line, is in
[docs/results-interpretation.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/results-interpretation.md).

- **Calibration (Q1):** every LLM's verbalized confidence is poorly calibrated on all
  three tasks, with excess ECE 0.08–0.25. On average it is overconfident by 0.10–0.27
  (exploratory). The classic in-domain baseline's excess ECE is consistent with
  calibrated on all three; on MT-Bench its confidence is below its accuracy on average
  (−0.086, exploratory). 9 of 19 pairs are separated.
- **Self-consistency, k = 3 (Q1b):** 1 of 9 pairs is separated against verbalized
  confidence, and it doesn't survive S1 (pilot-seen examples removed).
- **Guarantees (Q2):** at α = 0.10, 1 of 14 LLM configurations on Banking77 and Aegis
  certifies a threshold (gpt-oss-120b on Banking77, 44.8% coverage). Classic certifies
  94.4% on Banking77 and 40.0% on Aegis. For all 7 configurations that certify, there is
  no evidence of a violation on the test halves.
- **Automation (Q3):** the cascade classic → gpt-oss-120b acts on 90.9% of Banking77 at
  risk 0.079, for about 6% of the LLM cascade's cost per decision.
- **Transfer (Q4):** thresholds don't transfer. gpt-oss-120b's threshold applied to
  qwen3.8-27b gave risk 0.201 against α 0.10: evidence of a violation.

Caveats: classic is trained in-domain and the LLMs are zero-shot; samples are small;
four free-tier models, three tasks.

## Development

Requires [uv](https://docs.astral.sh/uv/). Python 3.12+ is fetched automatically.

```sh
uv sync --all-extras    # create .venv with every optional extra
uv run pytest           # tests (no network)
uv run ruff check       # lint
uv run ruff format      # format
uv run mypy             # type check (strict)

# A free fake decider over the Banking77 sample, then its metrics:
uv run ask-or-act run configs/fake-banking77.toml --dry-run   # plan + cost estimate only
uv run ask-or-act run configs/fake-banking77.toml             # saved under runs/
uv run ask-or-act metrics runs/<run-id>                       # metrics with 95% CIs
uv run ask-or-act metrics runs/<run-a> runs/<run-b>           # paired comparison

# Free baselines, then a real provider (keys in .env, never committed):
uv run ask-or-act run configs/baselines/classic-banking77.toml
uv run --env-file .env ask-or-act run configs/smoke/groq-gpt-oss-120b-banking77.toml --dry-run
uv run --env-file .env ask-or-act run configs/smoke/groq-gpt-oss-120b-banking77.toml --yes
```

Optional extras: `providers` (HTTP for the model adapters), `classic` (scikit-learn,
for the classic baseline) and `data` (Hugging Face downloads). Deciders, confidence
signals, prices and free-tier limits are in
[docs/deciders.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/deciders.md).
Adapters for Gemini, OpenAI and the Gemini Decisions API exist and are tested on
recorded responses only; the study didn't use them. On a free tier, a run that hits
the daily limit stops cleanly, and re-running it later resumes from the cache.

CI runs lint, format, type checks and tests on Python 3.12, 3.13 and 3.14. The papers
this builds on are in
[docs/research.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/research.md),
the datasets in
[docs/datasets.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/datasets.md),
and the release history in
[CHANGELOG.md](https://github.com/samadarsh/ask-or-act/blob/main/CHANGELOG.md).

## License

MIT. See [LICENSE](https://github.com/samadarsh/ask-or-act/blob/main/LICENSE).
