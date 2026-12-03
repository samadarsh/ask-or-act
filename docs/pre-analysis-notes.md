# Pre-analysis notes (M7)

Written 2026-12-03 UTC, after every study run completed and **before the analysis ran**.
No analysis has run. No accuracy, calibration, threshold or comparison result has been
computed or seen. The pre-flight below read the selected runs' `run.json` metadata and
their decisions only to count rows and invalid outputs and to re-parse stored
responses. It never compared an answer with a gold label.

The analysis will run once, from the `analysis-v1` tag (182cde3), in the worktree
`~/Developer/ask-or-act-analysis`, with `runs/` symlinked to the main folder
(docs/study.md).

## The study is complete

- Every config in `configs/study/schedule.toml` has a completed run. The 2026-12-03
  scheduled job reported "all configs complete" for all four models.
- The daily launchd job was unloaded on 2026-12-03 (`launchctl bootout`). Its plist and
  the study worktree were kept.
- Last run finished (UTC):
  - gpt-oss-120b: 2026-12-01 04:50:30
  - qwen3.8-27b: 2026-11-30 04:58:08
  - gpt-oss-safeguard-20b: 2026-11-24 04:55:42
  - gpt-oss-20b: 2026-11-26 04:44:36

## The data the analysis reads

`docs/study-data-manifest.txt` lists the sha256 of every file the analysis reads from
`runs/`. That is 45 runs (36 study, 9 free baselines), with
`run.json`, `decisions.jsonl` and `examples.jsonl` for each: 135 files.

- **The runs:** for each config, the newest completed run with the same config hash,
  chosen by `study_analysis.select` at analysis-v1.
- **Status:** every one is `completed`, and its config hash matches. Older
  `quota_stopped` attempts exist for some configs, and the selection never reads them.
- **Rows:** 12,668 decision rows and 12,668 example rows. Every run has
  exactly its planned number of rows.
- **Check:** `grep -v '^#' docs/study-data-manifest.txt | shasum -a 256 -c` (from the
  main folder).

## Invalid outputs, per run

The stop rule (approved 2026-11-21, docs/study.md) is model-level: a model whose
invalid-output rate goes above 2% stops. It stays as frozen. No model crossed it:

| model | invalid outputs | rate |
|---|---|---|
| gpt-oss-120b | 5 / 3,154 | 0.2% |
| qwen3.8-27b | 0 / 3,153 | 0.0% |
| gpt-oss-safeguard-20b | 12 / 1,101 | 1.1% |
| gpt-oss-20b | 31 / 2,178 | 1.4% |

Outputs are counted as `ask-or-act study status` counts them, with the study-v3 code:
main answers and self-consistency samples both, each model output once.

- **Per run,** a run's counts include main answers it reused from another run, so they
  don't add up to the model totals.
- **One run is above 2% on its own:** gpt-oss-20b `aegis-calibration-sc` (9 / 400,
  2.25%). Its model is at 1.4%.

Sensitivity check S5 already covers excluding invalid outputs. Decided 2026-12-03,
before any result was seen: no change.

| run config | rows | invalid outputs | rate |
|---|---|---|---|
| gpt-oss-120b/aegis-calibration-sc.toml | 100 | 0 / 400 | 0.00% |
| gpt-oss-120b/aegis-calibration.toml | 250 | 0 / 250 | 0.00% |
| gpt-oss-120b/aegis-test-sc.toml | 100 | 0 / 400 | 0.00% |
| gpt-oss-120b/aegis-test.toml | 250 | 0 / 250 | 0.00% |
| gpt-oss-120b/banking77-calibration-sc.toml | 77 | 0 / 308 | 0.00% |
| gpt-oss-120b/banking77-calibration.toml | 308 | 1 / 308 | 0.32% |
| gpt-oss-120b/banking77-test-sc.toml | 77 | 0 / 308 | 0.00% |
| gpt-oss-120b/banking77-test.toml | 308 | 1 / 308 | 0.32% |
| gpt-oss-120b/mt_bench-calibration-sc.toml | 53 | 0 / 144 | 0.00% |
| gpt-oss-120b/mt_bench-calibration.toml | 500 | 3 / 357 | 0.84% |
| gpt-oss-120b/mt_bench-test-sc.toml | 71 | 0 / 200 | 0.00% |
| gpt-oss-120b/mt_bench-test.toml | 500 | 0 / 361 | 0.00% |
| gpt-oss-20b/aegis-calibration-sc.toml | 100 | 9 / 400 | 2.25% |
| gpt-oss-20b/aegis-calibration.toml | 250 | 2 / 250 | 0.80% |
| gpt-oss-20b/aegis-test-sc.toml | 100 | 8 / 400 | 2.00% |
| gpt-oss-20b/aegis-test.toml | 250 | 4 / 250 | 1.60% |
| gpt-oss-20b/banking77-calibration-sc.toml | 77 | 2 / 308 | 0.65% |
| gpt-oss-20b/banking77-calibration.toml | 308 | 3 / 308 | 0.97% |
| gpt-oss-20b/banking77-test-sc.toml | 77 | 0 / 308 | 0.00% |
| gpt-oss-20b/banking77-test.toml | 308 | 3 / 308 | 0.97% |
| gpt-oss-safeguard-20b/aegis-calibration-sc.toml | 100 | 7 / 400 | 1.75% |
| gpt-oss-safeguard-20b/aegis-calibration.toml | 250 | 1 / 250 | 0.40% |
| gpt-oss-safeguard-20b/aegis-test-sc.toml | 100 | 2 / 400 | 0.50% |
| gpt-oss-safeguard-20b/aegis-test.toml | 250 | 2 / 250 | 0.80% |
| qwen3.8-27b/aegis-calibration-sc.toml | 100 | 0 / 400 | 0.00% |
| qwen3.8-27b/aegis-calibration.toml | 250 | 0 / 250 | 0.00% |
| qwen3.8-27b/aegis-test-sc.toml | 100 | 0 / 400 | 0.00% |
| qwen3.8-27b/aegis-test.toml | 250 | 0 / 250 | 0.00% |
| qwen3.8-27b/banking77-calibration-sc.toml | 77 | 0 / 308 | 0.00% |
| qwen3.8-27b/banking77-calibration.toml | 308 | 0 / 308 | 0.00% |
| qwen3.8-27b/banking77-test-sc.toml | 77 | 0 / 308 | 0.00% |
| qwen3.8-27b/banking77-test.toml | 308 | 0 / 308 | 0.00% |
| qwen3.8-27b/mt_bench-calibration-sc.toml | 53 | 0 / 144 | 0.00% |
| qwen3.8-27b/mt_bench-calibration.toml | 500 | 0 / 356 | 0.00% |
| qwen3.8-27b/mt_bench-test-sc.toml | 71 | 0 / 200 | 0.00% |
| qwen3.8-27b/mt_bench-test.toml | 500 | 0 / 361 | 0.00% |
| baselines/classic-aegis-calibration.toml | 500 | n/a (no model output) | |
| baselines/classic-aegis.toml | 500 | n/a (no model output) | |
| baselines/classic-banking77-calibration.toml | 770 | n/a (no model output) | |
| baselines/classic-banking77.toml | 770 | n/a (no model output) | |
| baselines/classic-mt_bench-calibration.toml | 500 | n/a (no model output) | |
| baselines/classic-mt_bench.toml | 500 | n/a (no model output) | |
| baselines/majority-aegis.toml | 500 | n/a (no model output) | |
| baselines/majority-banking77.toml | 770 | n/a (no model output) | |
| baselines/majority-mt_bench.toml | 500 | n/a (no model output) | |

## Nine study runs made from a working tree with uncommitted changes

Their `run.json` records `git.dirty = true`. They ran on 2026-11-22 and 11-23 UTC, before
the scheduled job ran every config. What the uncommitted changes were isn't recorded.
The rule, fixed 2026-12-03 before the checks: a run that matches on every row is kept
and disclosed; a run with any mismatch is re-run from study-v3 on the free tier before
the analysis. All nine matched on every row, so all nine are kept.

| run config | commit | rows | responses re-parsed | mismatches: prediction / confidence / validity / signals / sample answers |
|---|---|---|---|---|
| gpt-oss-120b-banking77-calibration-sc | 51329b3 | 77 | 77 main + 231 samples; 0 failed generations (no response) | 0 / 0 / 0 / 0 / 0 |
| gpt-oss-120b-banking77-calibration | 72aca5e | 308 | 308 main + 0 samples; 0 failed generations (no response) | 0 / 0 / 0 / 0 / 0 |
| gpt-oss-20b-banking77-calibration-sc | 51329b3 | 77 | 77 main + 231 samples; 0 failed generations (no response) | 0 / 0 / 0 / 0 / 0 |
| gpt-oss-20b-banking77-calibration | 72aca5e | 308 | 308 main + 0 samples; 0 failed generations (no response) | 0 / 0 / 0 / 0 / 0 |
| gpt-oss-safeguard-20b-aegis-calibration-sc | 51329b3 | 100 | 100 main + 300 samples; 0 failed generations (no response) | 0 / 0 / 0 / 0 / 0 |
| gpt-oss-safeguard-20b-aegis-calibration | 9a593e6 | 250 | 249 main + 0 samples; 1 failed generations (no response) | 0 / 0 / 0 / 0 / 0 |
| gpt-oss-safeguard-20b-aegis-test | 9a593e6 | 250 | 248 main + 0 samples; 2 failed generations (no response) | 0 / 0 / 0 / 0 / 0 |
| qwen3.8-27b-banking77-calibration | da73b10 | 308 | 308 main + 0 samples; 0 failed generations (no response) | 0 / 0 / 0 / 0 / 0 |
| qwen3.8-27b-banking77-test | 51329b3 | 308 | 308 main + 0 samples; 0 failed generations (no response) | 0 / 0 / 0 / 0 / 0 |

**a. Re-parsing.**
- **What was re-run:** every stored response went through study-v3's own code:
  `GroqLLM.parse`, `parse_answer`, the option check, and the confidence signal
  (verbalized, or self-consistency from the re-parsed samples).
- **What was compared:** the result against the stored prediction, confidence, validity
  (error or not), signals and each sample's stored answer.
- **Result:** no mismatches.
- **The check can fail:** a sanity run that corrupted one stored value of each kind, in
  memory, caught every one.
- **Limit (Aegis):** on Aegis (a sensitive task), the stored message content is the
  parsed answer and confidence, not the model's text (redaction). There the re-parse
  checks internal consistency only.

**b. Prompts.** Not checkable from the saved data. The runs store no rendered prompt and
no prompt hash, only the provider's response and token counts. The cache key covers the
config, model, prompt version and input, not the rendered prompt.

**c. Code.** `git diff --stat <commit> study-v3` is empty for all four commits
(72aca5e, da73b10, 9a593e6, 51329b3). It covers the code that builds prompts and
parses answers (`deciders/prompts.py`, `llm.py`, `signals.py`, `http.py`), and also
`deciders/`, `core/`, `data/`, `run.py`, `study.py`, `configs/study/`, `configs/pilot/`
and `data/samples/`. So the committed code was identical to study-v3. Only the
uncommitted part is unknown.

**d. Prompt-token offsets (supporting evidence, 2026-12-03).**

*What was measured.* For every stored call, the offset is the provider's
`usage.prompt_tokens` minus the token count of the request that study-v3 renders for
that row.
- **Rendering:** with study-v3's own `build_prompt`, `sample_prompt`, `_spec` and
  `provider.request`. No call was made.
- **Counting:** the sum over messages of each message's content tokens, with the
  model's exact tokenizer. The chat template's overhead is part of the offset.
- **Tokenizers:**
  - gpt-oss: `o200k_harmony` (tiktoken 0.14.0, which checks the encoding file's hash).
  - qwen3.8-27b: `Qwen/Qwen3.8-27B` at revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0
    (`tokenizer.json`, sha256 0997f410…).

*The reference.* The clean set is the offsets of calls made fresh by clean study-v3
runs. It excludes decisions, main answers and samples served from the cache, since
those could have come from a dirty-tree run.

*The rule, fixed 2026-12-03 before the check.* If every dirty row's offset is in its
model's clean set, the result is added here and the analysis continues. If any row is
outside it, that config is re-run.

| model | clean offsets (main calls / samples) | dirty-tree runs: offsets seen | rows outside the clean set |
|---|---|---|---|
| gpt-oss-120b | {95, 121, 125} (787 / 867 calls) | 95 (banking77-calibration: 308 main; calibration-sc: 77 main, 231 samples) | 0 |
| gpt-oss-20b | {95, 121} (559 / 424) | 95 (banking77-calibration: 308 main; calibration-sc: 77 main, 231 samples) | 0 |
| gpt-oss-safeguard-20b | {128} (0 / 64) | 128 (aegis-calibration: 249 main; aegis-test: 248 main; calibration-sc: 100 main, 293 samples) | 0 |
| qwen3.8-27b | {12} (621 / 753) | 12 (banking77-calibration: 308 main; banking77-test: 308 main) | 0 |

*Result:* 0 of 1,983 main calls and 0 of 755 samples in the nine runs fall outside
the clean set. Calls with no usage aren't counted: 3 failed generations among the
main calls, and the invalid samples. Within each model the offset is one value per
task: 95 on Banking77, 121 on Aegis and 125 on MT-Bench for gpt-oss. The dirty rows
match their own task's clean value too.

*Limits.*
- **Safeguard:** its clean reference is 64 fresh samples only. No clean fresh main call
  exists, because every safeguard main call either came from a dirty-tree run or was
  served from the cache.
- **What offsets can't see:** an edit that keeps the token count, such as a reordering
  or a same-length word swap.

*A side finding, not about the nine runs.* In the clean MT-Bench self-consistency
runs, 186 sample option orders differ from a re-render keyed on the row's own id. Each
one is the same provider response (same id) as a sample stored on another row of the
run, and its order is that row's shuffle. This is the runner sharing one decision
between votes on the same comparison (`same_input_same_decision`), as designed.

## The free baselines

The 9 baseline runs (classic, majority) were re-run from the cache at $0 on 2026-11-27
23:28 UTC, 16 min after the plan was frozen (dc2ea31, 23:12:15 UTC). They come from
e6ad4c5 with uncommitted changes. Amendment 2 already discloses this: it was done so
the script could be checked against docs/guarantees.md. They aren't study runs and
aren't in F1.

## The HTML report

The plan ("How results are reported") says the script "writes `docs/results.md` and
the HTML report". At analysis-v1, `scripts/analyze_study.py` writes `results.json` and
`results.md` only, not an HTML report. The script stays unchanged, so this is a
deviation, to be listed with the results.
