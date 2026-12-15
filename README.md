<div align="center">

# ask-or-act

**Know when your AI can decide on its own, and when it should ask a human: a confidence threshold with a statistical guarantee on the error rate, from a file of the model's decisions.**

[![PyPI](https://img.shields.io/pypi/v/ask-or-act)](https://pypi.org/project/ask-or-act/)
[![Python](https://img.shields.io/pypi/pyversions/ask-or-act)](https://pypi.org/project/ask-or-act/)
[![CI](https://github.com/samadarsh/ask-or-act/actions/workflows/ci.yml/badge.svg)](https://github.com/samadarsh/ask-or-act/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/samadarsh/ask-or-act/blob/main/LICENSE)
[![Try it in your browser](https://img.shields.io/badge/try_it-in_your_browser-orange)](https://samadarsh.github.io/ask-or-act/)

[Try it in your browser](https://samadarsh.github.io/ask-or-act/) · [Documentation](https://github.com/samadarsh/ask-or-act/tree/main/docs) · [Study results](https://github.com/samadarsh/ask-or-act/blob/main/docs/results-interpretation.md) · [Changelog](https://github.com/samadarsh/ask-or-act/blob/main/CHANGELOG.md)

<a href="https://samadarsh.github.io/ask-or-act/"><img src="https://raw.githubusercontent.com/samadarsh/ask-or-act/main/docs/images/playground.png" alt="The ask-or-act playground running the demo in a browser" width="820"></a>

<sub>The real package running in the browser with Pyodide. No server: files you open never leave the page.</sub>

| 816 | 1 | 4 LLMs × 3 tasks | $0 |
|:---:|:---:|:---:|:---:|
| tests, run on Python 3.12–3.14 in CI | required dependency (NumPy) | in a pre-registered benchmark study | cost of that study, on a free tier |

</div>

`ask-or-act` takes a file of a model's decisions, each with the model's confidence and the
right answer from a human. It tells you how good the decisions are, whether the confidence
can be believed, and above what confidence the model can act without a person checking.

## Why

AI systems make many small decisions: which team a ticket goes to, whether a message is
safe, which of two answers is better, whether an agent should *act*, *ask* a clarifying
question, or *escalate*. Each comes with a confidence score, and two questions usually go
unanswered:

1. **Is the confidence honest?** A model that says "95%" may be right only 80% of the time.
2. **Where should the line be?** Above what confidence is it safe to act without a human,
   and does that line still hold after the model or prompt changes?

`ask-or-act` answers both from data you already have, and says so plainly when no safe
line exists.

## Highlights

- **Thresholds with a guarantee.** Fixed-sequence testing from *Trust or Escalate*
  ([arXiv 2407.18370](https://arxiv.org/abs/2407.18370)) picks a threshold at which at most
  α of the acted-on decisions are wrong, with probability at least 1 − δ, and checks it on a
  held-out test half.
- **Calibration that accounts for sample size.** ECE, Brier score, reliability diagrams and
  risk–coverage, each with a 95% bootstrap interval, plus a *noise floor*: the ECE a
  perfectly calibrated model would still show at your sample size.
- **Paired model comparisons.** Exact McNemar and a paired bootstrap on the same ids,
  Holm-corrected, so "model B is better" means more than noise.
- **A CI gate.** Fails a pull request only when a new model is worse beyond a tolerance and
  beyond noise. Ships as a GitHub Action.
- **A one-file HTML report** that opens offline.
- **Works with any model.** It reads a plain predictions file, so it doesn't matter which
  model or API produced it.
- **Runs locally.** NumPy is the only required dependency. The analysis commands make no
  network connections and send no telemetry.

## Installation

```sh
uv tool install ask-or-act   # uv fetches Python 3.12+ itself if you don't have it
```

Or with pip (Python 3.12 or newer):

```sh
pip install ask-or-act
```

If pip says "No matching distribution found", your Python is older than 3.12.

## Quickstart

```sh
ask-or-act demo
```

This writes an example file (a simulated, overconfident support-ticket router; no text,
no download) and its HTML report into `./ask-or-act-demo/`, then prints the result:

```text
Act when confidence ≥ 0.925; ask a human below. Covers 59% of decisions.

  Guarantee: at most 10% of acted-on decisions are wrong (α = 0.1), unless the
    calibration sample was unlucky, which has probability ≤ 10% (δ = 0.1).
  Test check: 7.7% wrong when acting [5.7%–10.1%], covering 59%: within α.
  Unlabelled rows: this would act on 323 of 500 (65%).
  No rule can reach α = 0.1 without escalating at least 3% of decisions.

Accuracy 82.3% [79.9%–84.5%]. Agreement with humans: κ = 0.80 [0.77–0.82].
Calibration: confidence overstates accuracy by about 8 points (mean confidence 90.0%).
  ECE 0.079 [0.062–0.103]; a perfectly calibrated model would show about 0.021 at this n
    (95th percentile 0.031), so this is beyond noise.
```

<p align="center">
  <img src="https://raw.githubusercontent.com/samadarsh/ask-or-act/main/docs/images/report.png" alt="Calibration table, risk-coverage curve and reliability diagram from the HTML report" width="820">
  <br>
  <sub>From the demo's HTML report: the calibration summary with its noise floor, the risk–coverage curve (the ring is the chosen threshold) and the reliability diagram.</sub>
</p>

`--overconfidence -1…3` changes how miscalibrated the simulated model is.

## Use it on your own predictions

Give it a CSV, TSV or JSONL file with one row per decision:

| Column | Required | Meaning |
|---|---|---|
| `id` | yes | A unique id for the decision |
| `prediction` | yes | What the model decided |
| `confidence` | yes | The model's probability that its answer is right |
| `human_label` | yes | The right answer (leave empty for rows nobody labelled) |
| `options` | no | The allowed answers for this row |
| `split` | no | `calibration` or `test`, to fix which half a row is in |
| `group` | no | Rows that must stay in the same half (same user, conversation or question) |

```sh
ask-or-act check preds.csv              # is the file usable, and what does it support?
ask-or-act thresholds preds.csv         # act above what confidence? (with a guarantee)
ask-or-act metrics preds.csv            # accuracy, calibration, ranking, with 95% CIs
ask-or-act compare a.csv b.csv          # is B better than A? paired tests, same ids
ask-or-act report preds.csv -o r.html   # one HTML page: summary, charts, thresholds
```

- **`check`** reports every problem at once, with line numbers and the flag that fixes
  it, such as `--confidence-scale percent` for 0–100 scores.
- **`thresholds`** chooses the threshold on a calibration half and reports it on a
  held-out test half. A minimum-abstention floor
  ([arXiv 2606.29054](https://arxiv.org/abs/2606.29054)) says up front when the target
  can't be reached without escalating at least some fraction of decisions.
- **`compare`** compares calibration by *excess ECE* (each model's ECE minus its noise
  floor), because raw ECE is biased upward by different amounts for different models.

Every command prints a short summary, or one JSON document with `--json`. The same
functions are a Python API:

```python
import ask_or_act as aoa

th = aoa.find_thresholds("preds.csv", alpha=0.10, delta=0.10)
print(th.summary())  # "Act when confidence ≥ 0.87; ask a human below. ..."
```

## Gate CI on your AI's decisions

`ask-or-act gate` compares a new predictions file with a baseline on the same ids, and
exits 1 only when the new one is **worse by more than a tolerance, beyond noise**, on
accuracy, calibration, coverage at your target risk, or whether the guarantee still holds.

```sh
ask-or-act gate new.csv --baseline eval/baseline.csv --expect "accuracy +0 to +2 points"
ask-or-act changelog --last 5      # what changed, what you expected, what happened
```

On GitHub, the composite Action comments the result on the pull request:

```yaml
# the 1.0.1 version commit; the v1.0.1 tag is on the next commit, which changes only
# docs and tests (a commit can't contain its own SHA). Always a full SHA, never a tag.
- uses: samadarsh/ask-or-act@672e350bcceb2867c9aefe6896c496f2279ea28e
  with:
    new: predictions.csv
```

Tolerances default to 1 point of accuracy, 0.02 of calibration and 5 points of coverage.
When nothing changed, the false-FAIL rate is at most 5%, and was 1.0% in a simulation with
the defaults. See [docs/gate.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/gate.md)
and a full workflow in
[examples/github/gate.yml](https://github.com/samadarsh/ask-or-act/blob/main/examples/github/gate.yml).

## Benchmark study

The 1.0 study used the tool to test four open-weight LLMs on Groq's free tier (gpt-oss-120b,
gpt-oss-20b, gpt-oss-safeguard-20b and qwen3.8-27b), a classic baseline (TF-IDF + logistic
regression) and a majority baseline, on three tasks: **Banking77** (77 banking intents),
**Aegis 2.0** (safe / unsafe content; the repository never shows its text, only ids) and
**MT-Bench** (LLM-as-a-judge against human votes). The questions, tests, corrections and
targets were pre-registered before the main analysis; the few exceptions are disclosed in
[docs/analysis-plan.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/analysis-plan.md).

| Finding | Result |
|---|---|
| The LLMs' stated confidence is poorly calibrated | Excess ECE 0.08–0.25 on every task; overconfident by 0.10–0.27 on average (exploratory). The classic baseline's excess ECE is consistent with zero. |
| At a 10% error target, few LLM setups can act alone | 1 of 14 LLM configurations on Banking77 and Aegis certified a threshold (gpt-oss-120b on Banking77, 44.8% coverage). The classic baseline certified 94.4% and 40.0%. All 7 certified configurations: no evidence of a violation on the test halves. |
| Thresholds don't transfer between models | gpt-oss-120b's threshold applied to qwen3.8-27b gave risk 0.201 against α 0.10: evidence of a violation. |
| A cheap first stage helps | The cascade classic → gpt-oss-120b acted on 90.9% of Banking77 at risk 0.079, for about 6% of the LLM cascade's cost per decision. |
| Self-consistency (k = 3) vs stated confidence | 1 of 9 pairs separated, and it doesn't survive removing the pilot-seen examples. |

Caveats: the classic baseline is trained in-domain while the LLMs are zero-shot, the test
sets are small (250–308 rows per task), and this is four free-tier models on three tasks.
The unedited output is
[docs/results.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/results.md), and
what it means, with every figure linked to its line, is in
[docs/results-interpretation.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/results-interpretation.md).

## Documentation

| Topic | Document |
|---|---|
| The CLI: design, every command, real outputs | [docs/cli-design.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/cli-design.md) |
| What the guarantee promises and assumes | [docs/guarantees.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/guarantees.md) |
| The CI gate and its false-FAIL simulation | [docs/gate.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/gate.md), [docs/gate-simulation.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/gate-simulation.md) |
| Models, confidence signals, prices, free-tier limits | [docs/deciders.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/deciders.md) |
| Datasets | [docs/datasets.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/datasets.md) |
| How the study ran | [docs/study.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/study.md) |
| The papers this builds on | [docs/research.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/research.md) |
| How releases are made | [docs/release.md](https://github.com/samadarsh/ask-or-act/blob/main/docs/release.md) |

## Development

Requires [uv](https://docs.astral.sh/uv/). Python 3.12+ is fetched automatically.

```sh
uv sync                 # create .venv, with every optional extra (the dev group)
uv run pytest           # tests (no network)
uv run ruff check       # lint
uv run ruff format      # format
uv run mypy             # type check (strict)
```

CI runs lint, format, type checks and tests on Python 3.12, 3.13 and 3.14.

<details>
<summary>Running models yourself</summary>

The repository can also run models and evaluate them (`ask-or-act run`, `study`, `judge`):

```sh
# A free fake decider over the Banking77 sample, then its metrics:
uv run ask-or-act run configs/fake-banking77.toml --dry-run   # plan + cost estimate only
uv run ask-or-act run configs/fake-banking77.toml             # saved under runs/
uv run ask-or-act metrics runs/<run-id>                       # metrics with 95% CIs

# Free baselines, then a real provider (keys in .env, never committed):
uv run ask-or-act run configs/baselines/classic-banking77.toml
uv run --env-file .env ask-or-act run configs/smoke/groq-gpt-oss-120b-banking77.toml --dry-run
uv run --env-file .env ask-or-act run configs/smoke/groq-gpt-oss-120b-banking77.toml --yes
```

Optional extras: `providers` (HTTP for the model adapters), `classic` (scikit-learn) and
`data` (Hugging Face downloads). Adapters for Gemini, OpenAI and the Gemini Decisions API
exist and are tested on recorded responses only; the study didn't use them. On a free tier,
a run that hits the daily limit stops cleanly, and re-running it resumes from the cache.
Only `run` calls model APIs, and only after you approve the cost.

</details>

## License

MIT. See [LICENSE](https://github.com/samadarsh/ask-or-act/blob/main/LICENSE).
