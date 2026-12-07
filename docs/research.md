# Research foundations

This file lists the papers and products ask-or-act builds on, and what we take from
each. Links were verified on 2026-11-18.

**Rule:** before implementing a statistical guarantee, read the original paper and cite
the exact theorem in the code. Theorem numbers are marked *TBD* below on purpose. They
get filled in when the code that relies on them is written, from the version of the
paper we actually read.

---

## 1. Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement

Jung, Brahman, Choi. ICLR 2025. [arXiv:2407.18370](https://arxiv.org/abs/2407.18370)

**What it does**
- It turns an LLM judge into a *selective* judge. The judge abstains (escalates) unless
  it is confident enough.
- The confidence threshold is chosen on a calibration set, using fixed-sequence
  multiple testing.
- With probability at least 1−δ, the judge's agreement with humans on the cases it does
  not abstain on is at least 1−α.

**Ideas from the paper**
- **Simulated Annotators:** a confidence estimate built from agreement across simulated
  annotators. It is presented as better calibrated than raw judge confidence.
- **Cascaded Selective Evaluation:** try a cheap judge first and escalate to a stronger
  judge, then to a human, only when needed.

**What we take**
- The fixed-sequence testing threshold search, for M3b.
- The cascade structure (cheap → strong → human). This is exactly act / ask / escalate.
- "Guaranteed human agreement" as the headline metric for judge mode (M4).

**Theorems cited (read in full, v1, the only version, 2024-07-25):**
- **§2.1, Eq. (4):** exact binomial (1 − δ) upper bound R̂⁺(λ) =
  sup{R : P(Bin(n(λ), R) ≤ ⌈n(λ)R̂(λ)⌉) ≥ δ}
  ([binomial.py](../src/ask_or_act/guarantees/binomial.py)).
- **§2.1, Eq. (5) and Theorem 1:** λ̂ = inf{λ : R̂⁺(λ′) ≤ α ∀ λ′ ≥ λ}, tested from the
  largest λ down; then P(agree | conf ≥ λ̂) ≥ 1 − α with probability ≥ 1 − δ
  ([fixed_sequence.py](../src/ask_or_act/guarantees/fixed_sequence.py)).
- **Appendix A.1** proves R̂⁺ is a valid bound at a fixed λ and applies it at λ̂. The
  step from a fixed λ to the selected λ̂ is the fixed-sequence argument (Bauer 1991),
  proved in Kotte v2 Lemma E.1, which we cite next to the code.
- **§2.3 Algorithm 1** (routing), **Algorithm 2 and Appendix A.2** (cascade calibration
  at δ/|M| per stage on previously-abstained examples; union bound)
  ([cascade.py](../src/ask_or_act/guarantees/cascade.py)). Caveat we flag: stage i's
  calibration data is not independent of earlier thresholds; `disjoint=True` fixes it.

---

## 2. Conformal abstention and conformal risk control

### 2a. Mitigating LLM Hallucinations via Conformal Abstention

Abbasi-Yadkori, Kuzborskij, Stutz, et al., 2024. [arXiv:2405.01563](https://arxiv.org/abs/2405.01563).
NeurIPS 2024 workshop: Statistical Frontiers in LLMs and Foundation Models.

**What it does**
- Uses a self-consistency score (how much sampled answers agree with each other) to
  decide when the model should say "I don't know".
- Sets the abstention threshold with conformal prediction / risk control, so the
  hallucination rate is bounded.

**What we take**
- Self-consistency as a confidence signal.
- Conformal risk control as a second guarantee method, next to Trust or Escalate.
  Comparing the two is a study result in its own right. Not in 1.0: see
  docs/guarantees.md, "Next pieces".

### 2b. When Can Conformal Risk Control Certify LLM Outputs? Bounds, Impossibility, and Adaptation for Structured Generation

Kotte, 2026. [arXiv:2606.29054](https://arxiv.org/abs/2606.29054). v1 is dated
2026-06-27 and v2 2026-09-07.

**What it does**
- It gives a lower bound on abstention. When the base risk μ exceeds the target α, any
  distribution-free method must abstain on at least a minimum fraction of inputs.
- This gives a closed-form test for whether a target is feasible at all, before running
  calibration.
- It reports that heuristic abstention policies miss the risk targets on 7.5–12.5% of
  settings.

**What we take**
- The minimum-abstention feasibility check. ask-or-act should tell the user "your
  target α is unreachable unless you escalate at least X% of traffic" before it searches
  for thresholds.

**Resolved (2026-11-18): v1 and v2 compared, and implemented from v2.** Both versions
number the result **Proposition 3** (§2.2), but they state it differently.

- **v1, "Minimum Abstention Lower Bound":**
  abstention ≥ (μ−α)/(1−α) − O(√(log(1/δ)/n)). The loss is in [0, 1], and the constant
  inside O(·) is not given.
- **v2, "Sharpened two-sided abstention floor":** let μ = E[R] and M = ess sup R ≤ 1,
  with α < M. Any selective predictor with E[R | emit] ≤ α has
  P(abstain) ≥ (μ−α)/(M−α) ≥ (μ−α)/(1−α).
  - It is exact at the population level.
  - For finite samples it gives a plug-in correction ε/(M−α), with
    ε = √(log(2/δ)/(2n)).
- **Relationship:** v1 is v2 with M = 1. For our 0/1 loss, M = 1 whenever any error
  occurs, so the two agree.
- **Rounding:** v2 also fixes rounding in the worked examples. CoNLL 72B, for example,
  is "≥16%" in v1 and "≥15.6%" in v2.

[feasibility.py](../src/ask_or_act/metrics/feasibility.py) cites v2, Proposition 3, and
is tested against v2's own worked numbers.

**Verified (2026-11-20) against the full v2 PDF**
- **Appendix E.4**, "Plug-in version (δ/2 + δ/2 split)": one-sided Hoeffding at δ/2,
  P(μ < μ̂ − ε) ≤ δ/2 with ε = √(log(2/δ)/(2n)), so abstention ≥ (μ̂ − α)/(M − α) −
  ε/(M − α). That is exactly `min_abstention_conservative`. E.4's worked numbers
  (n = 1000, δ = 0.1: ε ≈ 0.0387, correction ≈ 0.043) are a test.
- **Joint statement:** E.4 holds the floor on the intersection with the paired risk
  guarantee (δ/2 each). On its own the floor holds at 1 − δ/2.
- **Also read for M3b:** §2 (Algorithm 1, the descending fixed-sequence scan) and
  Appendix E.2 **Lemma E.1**, the validity proof for the scan-selected threshold. It
  needs no monotonicity of risk in λ. Its candidate filter n(λ) ≥ 20 depends on the
  calibration scores; the proof conditions on the scores, which controls the
  score-conditional risk. We use a fixed grid instead (see docs/guarantees.md).

### 2c. Background: the original conformal risk control paper

This is not in the brief, but it is likely the theorem we cite.

Angelopoulos, Bates, Fisch, Lei, Schuster. *Conformal Risk Control.*
[arXiv:2208.02814](https://arxiv.org/abs/2208.02814). ICLR 2024.

Related: *Learn then Test* (Angelopoulos et al.,
[arXiv:2110.01052](https://arxiv.org/abs/2110.01052)). It is the general framework that
fixed-sequence testing in Trust or Escalate fits into.

---

## 3. Comparing LLM confidence signals

### 3a. When Calibration Rankings Reverse: Accuracy-Controlled Evaluation (ACE)

[arXiv:2606.30814](https://arxiv.org/abs/2606.30814). v2 is dated 2026-08-31.

**What it does**
- It argues that raw calibration metrics such as ECE are confounded by accuracy. A more
  accurate model can look "better calibrated" just because it is more often right.
- Many apparent calibration advantages shrink or reverse once accuracy is controlled.
- It proposes an evaluation with three accuracy-controlled views.

**Details** (read in full, v2, for M2). Title: *When Calibration Rankings Reverse:
Accuracy-Controlled Evaluation for Fair Comparison of LLMs* (EMNLP 2026). The three views
are defined in §4:
- **DA, distribution-aligned (§4.2).** Importance-weight the higher-accuracy model's
  examples to the lower accuracy:
  - weight a_low/a_high on its right answers;
  - weight (1−a_low)/(1−a_high) on its wrong ones;
  - then compute weighted ECE and Brier.
- **IA, instance-aligned (§4.1).** Keep only the examples where both models are right
  or both are wrong.
- **CA, candidate-aligned (§4.3).** Each model scores the pooled candidate answers.

Recommendations (§6):
- Use DA as the default.
- Use IA "as a corroborating check".
- Treat CA "as a diagnostic tool".

Other details:
- CIs come from 2,000 paired bootstrap resamples (Appendix E.6).
- Kish ESS/N below 0.5 is flagged (Appendix E.5).
- The paper does not state the bin count or binning scheme.

**What we take** (implemented in [ace.py](../src/ask_or_act/metrics/ace.py)):
- All of the above, reported whenever `ask-or-act metrics` compares two runs.
- A *reversal* flag, raised when the raw gap and an aligned gap have opposite signs,
  with its bootstrap stability.
- Our choices where the paper is silent:
  - equal-width bins, the same as the rest of the report;
  - in CA, a candidate chosen by both models counts once.

### 3b. Other signal comparisons found during the literature check

These are candidates and have not been read in full yet.

- **Beyond Logprobs: A Multi-Signal Confidence Engine.**
  [arXiv:2606.24420](https://arxiv.org/abs/2606.24420). Combines logprob features with
  entropy, plus isotonic or Lasso calibration.
- **Rethinking Verbalized Confidence for LLM-as-a-Judge.**
  [arXiv:2609.10996](https://arxiv.org/abs/2609.10996).
  - On post-2025 proprietary models, verbalized confidence beats logprobs for judging.
  - Some APIs no longer expose logprobs, which matters for which signals we can support.
- **How do LLMs Compute Verbal Confidence?**
  [arXiv:2603.17839](https://arxiv.org/abs/2603.17839). Verbal confidence is not fully
  explained by token probabilities, so the two signals carry complementary information.
  That is the motivation for a hybrid.

### 3c. Evaluation Pitfalls and Sparsity Limitations in LLM-based Confidence Estimates for Classification

Merdjanovska, Zaidan, Rücklé (Humboldt-Universität zu Berlin / Amazon). Findings of
ACL 2026. [arXiv:2608.04899](https://arxiv.org/abs/2608.04899), v1 dated 2026-08-05.
DOI [10.18653/v1/2026.findings-acl.1671](https://doi.org/10.18653/v1/2026.findings-acl.1671).

**This is "the hybrid verbalization-logprob method".** The paper calls it
**verbalization logprobs** (§4).
- The model is asked for a verbalized confidence between 0 and 100. Instead of reading
  off the sampled digits, we take the expected value under the digit-token
  distributions:

  conf = Σ_{d=0..9} 10·d·P(x_i = d) + Σ_{d=0..9} d·P(x_{i+1} = d)

  Here x_i is the tens-digit token and x_{i+1} is the units-digit token.
- Quote from §4: it "weighs verbalized confidence digits by their token probabilities."
- It needs one inference call, at about 1.7× the cost of vanilla verbalization. The
  alternative, verbalization sampling (mean over 4 samples), costs about 6.8×.

**Assumptions**
- The two digit positions are treated as independent. Footnote 6 calls this an
  approximation; the exact version would condition the units digit on the tens digit.
- Each digit must be a single token. Check this per tokenizer.
- It needs logprobs, so it cannot run on APIs that don't return them.

**Headline results** (Qwen3-32B, Table 3)

| Method | AUARC | AUROC | ECE |
|---|---|---|---|
| Vanilla verbalization | 0.713 | 0.661 | 0.235 |
| Verbalization logprobs | 0.736 | 0.670 | 0.234 |

- The method mainly helps **ranking**: AUARC (area under the accuracy–rejection curve)
  and AUROC improve.
- **ECE barely moves.** Better selective prediction is not the same thing as better
  calibration.
- **Unique confidence values:** vanilla verbalization produces only 8–12 per dataset,
  while verbalization logprobs produce 630–2,227 (Table 4).
- **Practical effect:** to reach ≥98% accuracy, vanilla verbalization must reject 39.7%
  of inputs, while verbalization logprobs reject 28.1% (§4).

**Calibration-measurement pitfalls for M2**

1. **Sparsity** (§3). Verbalized confidences take very few distinct values. For example,
   45–93% of them fall on the top-5 values. Consequences:
   - The risk–coverage curve has only a handful of real operating points.
   - Threshold search (M3b) can only choose between those points.

   We report the number of unique confidence values for every decider.
2. **AUARC interpolation** (§3, §5). AUROC and AUPRC are conventionally computed
   stepwise, but AUARC is often computed with linear (trapezoidal) interpolation. With
   sparse scores, linear interpolation invents operating points that don't exist.
   - Switching between linear and stepwise reorders methods. Consistency sampling falls
     from rank 1 to rank 5 (Table 2).
   - The paper says "the correct way is to use stepwise interpolation".

   **We compute all risk–coverage areas stepwise,** handling ties by treating
   tied-confidence groups as a single block.
3. **Ties.** A direct consequence of sparsity: many examples share one confidence value.
   Coverage can only move in jumps at tie groups. Metrics must not break ties in a way
   that depends on example order.

The paper does not discuss ECE-binning pitfalls or accuracy confounds. For the latter,
see ACE (§3a).

---

## 4. LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing

Li et al., 2026. [arXiv:2601.07206](https://arxiv.org/abs/2601.07206). Findings of ACL
2026. Code: [ynulihao/LLMRouterBench](https://github.com/ynulihao/LLMRouterBench)

**What it does**
- Over 400K instances from 21 datasets and 33 models.
- Metrics for both pure performance and performance–cost trade-offs, plus 10 routing
  baselines.
- It reports that commercial routers often fail to beat the single best model.

**What we take**
- Always compare routers against the "always-strong" and "always-cheap" baselines.
- Report cost alongside quality.
- Later, possibly use it as an extra routing dataset for M7.

---

## 5. LLM-as-a-judge bias studies

- **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.** Zheng et al., NeurIPS 2023
  Datasets & Benchmarks. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
  - Documents position, verbosity and self-enhancement bias.
  - Source of the MT-Bench human judgments dataset.
  - **Agreement (§4.1, v4):** the probability that two random individuals, "but not
    identical", agree on a random question.
  - **Tie setups (Table 5):** S1 keeps ties, and counts position-inconsistent LLM
    verdicts as ties. S2 uses non-tie votes only.
  - **Published human–human agreement (Table 5):** 63% / 81% (turn 1) and 67% / 82%
    (turn 2), for S1 / S2.
  - **Our replication** on the 500-vote test half, after converting labels to model
    names: 0.606 [0.533, 0.682] / 0.815 [0.740, 0.882]. Both CIs contain the published
    values. Comparing raw display-order labels instead gives 0.409 / 0.498, near chance.
- **Large Language Models are not Fair Evaluators.** Wang et al., 2023.
  [arXiv:2305.17926](https://arxiv.org/abs/2305.17926)
  - Answer order changes verdicts.
  - Proposes balanced position calibration: evaluate both orders.
- **Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge.** Ye et al., 2024.
  [arXiv:2410.02736](https://arxiv.org/abs/2410.02736). A framework (CALM) covering 12
  bias types.

**What we take (M4)**
- Judge mode runs every pairwise comparison in both orders.
- It reports a position-consistency rate.
- It treats an order-dependent verdict as low confidence, which is a natural escalate
  signal.
- Verbosity bias is checked by regressing the verdict on the answer-length difference.

---

## 6. Self-Improvement Memory Enables Continual Recursive Self-Improvement ("SIM")

Yu et al. (Google Cloud AI, Google DeepMind, Penn State), 2026.
[arXiv:2611.18856](https://arxiv.org/abs/2611.18856)

**What it does**
- An optimizer that edits an agent's harness keeps a memory of past edits, grouped by
  the recurring problem each edit addressed.
- Each memory entry stores:
  - the rationale
  - the predicted outcome
  - the observed outcome
  - the evaluation context
- Continuing optimization with this memory beat continuing without it. Across 10 paired
  runs the average gain was +2.36 points (p = 0.003).

**What we take**
- The structure of the M6 decision changelog: root cause, change and rationale,
  expected effect recorded before the run, observed metrics, and context (model, prompt,
  dataset).
- Grouping entries by root cause makes repeated failed fixes visible.

---

## 7. Gemini Decisions API (Gemini Decision 1)

Google, launched 2026-11-11.
- [Docs](https://aistudio.google.com/docs/decisions-api)
- [Launch post](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/)

**What it is**
- A model that returns probabilities instead of text. It produces zero output tokens.
- Question types:
  - `noul` (yes/no): a probability clamped to [0.01, 0.99].
  - `choice`: one option out of 2–255, with a probability for every option.
  - `score`: an ordinal scale.
- Each response includes a `confidence`, which is the top option's probability.
- Up to 1,000 questions per request share one input, and that input is billed once.
- Endpoint: `v1beta` only. Model: `gemini-decision-1`.

**Cost and limits**
- Input costs $0.10 per 1M tokens on the paid tier, and output costs nothing.
  - The price was relayed from a summary of the pricing page. Re-check it before any
    cost estimate.
- The free tier has these rate limits:
  - 200 RPM
  - 50k TPM
  - 10k RPD
- On the free tier, data is used to improve Google's products.

**Caveats that matter to us**
- Google says the probabilities are "calibrated" but does not say how that was measured.
  Testing that claim is a core result of this project.
- `choice` always spreads probability over the listed options, even when none fits. The
  docs recommend adding a catch-all option or a separate yes/no scope check.
- Option keys are sorted alphabetically before evaluation.
- The yes/no clamp means a threshold above 0.99 can never fire.
- No batch API and no context caching.

**What we take**
- A first-class decider in M3. Its native probabilities are one of the confidence
  signals compared in the study.

---

## Next pieces (not started)

### A borderline-certificate hint

**The problem.** The 1 − δ of a certified threshold is over all calibration samples,
including the ones that certify nothing (docs/guarantees.md). For a borderline model,
whose error rate near the top of the scale is close to α, few samples certify, and the
ones that do were often lucky. `thresholds` could say so. The aim is a hint that fires
on borderline models and stays quiet on comfortable ones.

**Tried and dropped (2026-12-07): a thin margin at λ̂.** Two definitions at the step
that certified λ̂, with α = δ = 0.1 and 4 scan starts (level δ/4 = 0.025):
- P: the p-value is above half its level.
- U: the upper error bound is within 2 points of α.

| data | P fires | U fires |
|---|---|---|
| `demo`, overconfidence 1 (the default), seeds 0–99 | 91% | 100% |
| `demo`, overconfidence 0, seeds 0–99 | 97% | 100% |
| `demo`, overconfidence 3, seeds 0–99 | 78% | 100% |

The default demo file (seed 0) fires both: λ̂ 0.925, p 0.0132 (0.53 of the level),
upper bound 0.097.

Why: the scan lowers the threshold until a test fails, so λ̂ is the lowest threshold
that still passes. On a fine grid its upper bound sits just under α (0.097–0.099
above). A thin margin at λ̂ is what every certificate looks like.

It doesn't pick out bad certificates either. In a borderline simulation (confidence
uniform on 0.80–0.98, P(right) = confidence − shift, 1,000 calibration rows, 400
samples per shift):

| shift | samples that certify | true risk > α given certified | unconditional |
|---|---|---|---|
| 0.06 | 11 / 400 | 4 / 11 | 1.0% |
| 0.07 | 5 / 400 | 5 / 5 | 1.2% |
| 0.08 | 1 / 400 | 1 / 1 | 0.2% |

At shift 0.06, U fired on all 11 certified samples, and P on 9. The true risk exceeded
α in 3 of the 9 where P fired and 1 of the 2 where it didn't. Unconditionally the
violations stay within δ, as the guarantee says; conditionally they don't.

**The idea to evaluate: the certification rate over calibration resamples.** Resample
the calibration half with replacement (say 200 draws), rerun the same pre-registered
scan on each, and report the share of resamples that certify any threshold. The demo
certifies on every seed, so it should score near 100%; a borderline model certifies
only on lucky samples, so it should score lower. The hint would read like "certified in
only 35% of resamples of your calibration rows: treat this threshold as borderline".
The cost is one scan per resample.

**The bias to check first.** The resamples are drawn from a sample that has just
certified, so they inherit its luck. The resampled rate estimates P(certify | the
empirical distribution), which is optimistic for exactly the samples the hint is meant
to flag: a winner's curse. Before it ships:
- In the simulation above, compare the resampled rate with the true certification
  probability (estimated there from 400 samples: about 3%, 1% and 0.25%), and check
  whether it separates violating from non-violating certificates.
- Pre-register the cutoff for "low" from that simulation and the fakes only, never from
  study data.
- It is a diagnostic, not a guarantee. If it is ever stated as one, it needs a paper and
  a theorem first (rule 4).
