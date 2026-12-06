# Study results: interpretation

**2026-12-03.** This reads [docs/results.md](results.md): the unedited output of
`scripts/analyze_study.py`, run at the `analysis-v1` tag (182cde3) and committed in
980c360. Line citations, like [L69](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L69), are
permanent links to that file in 980c360. The wording follows the plan
(docs/analysis-plan.md, "How results are reported"):
- "separated" or "not separated" for comparisons;
- "no evidence of a violation" for guarantees that weren't rejected;
- never "equal" or "the guarantee holds".

Some figures below aren't in results.md: the ones marked *(check)*, and the
exploratory table on the direction of miscalibration. They were computed after the
analysis, read-only, from the same runs with the analysis-v1 code. They are
descriptive, not tests.

## Q1. Which decider is best calibrated?

**Measure.** The paired gap in excess ECE: raw ECE minus each decider's own noise floor
(Amendment 2). The family F1 has 19 tests, Holm at FWER 0.05, and **9 are separated**
([L113](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L113)).

| dataset | separated (better calibrated first) | line |
|---|---|---|
| Banking77 | gpt-oss-120b over qwen3.8-27b | [L69](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L69) |
| Banking77 | gpt-oss-20b over qwen3.8-27b | [L72](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L72) |
| Banking77 | classic over gpt-oss-120b, qwen3.8-27b and gpt-oss-20b | [L71](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L71), [L73](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L73), [L74](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L74) |
| Aegis | classic over qwen3.8-27b and gpt-oss-20b | [L81](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L81), [L83](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L83) |
| MT-Bench | gpt-oss-120b over qwen3.8-27b | [L85](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L85) |
| MT-Bench | classic over qwen3.8-27b | [L87](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L87) |

- **Not separated:** the other 10 pairs, including Banking77 gpt-oss-120b vs
  gpt-oss-20b ([L70](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L70)) and every Aegis pair among the four LLMs ([L75–L77](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L75-L77), [L79](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L79), [L80](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L80), [L82](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L82)).
- **Per decider** ([L119–L130](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L119-L130)):
  - every LLM's excess ECE is well above 0, from 0.081 to 0.250, and its interval
    excludes 0;
  - classic's is −0.003, 0.013 and 0.049, and each interval includes 0.

**Sensitivity checks**
- **S1, without the pilot-seen test examples, strengthens Q1.** All 9 separations stay,
  and 2 are added: Aegis classic over gpt-oss-120b ([L240](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L240)) and classic over
  gpt-oss-safeguard-20b ([L246](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L246)). F1 has 11 rejections ([L275](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L275)).
- **S5, failed calls excluded:** 10 rejections. It adds Aegis classic over
  gpt-oss-safeguard-20b ([L522](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L522), [L551](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L551)).
- **S2, MT-Bench at vote level:** all 3 MT-Bench pairs are separated, adding classic
  over gpt-oss-120b ([L392](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L392), [L403](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L403)).
- No check turns a primary separation into "not separated".

**DA vs excess ECE on the real data: Banking77, gpt-oss-120b vs gpt-oss-20b.**
- **Accuracy:** 0.828 vs 0.789.
- **Excess ECE:** the gap is −0.017 [−0.046, 0.011], not separated ([L70](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L70)). The raw ECE gap
  points the same way: −0.018 [−0.046, 0.010].
- **The ACE DA view:** +0.018 [0.003, 0.033] ([L94](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L94)). Read as a verdict, that interval
  excludes 0 and calls the *more accurate* model worse calibrated. The output flags a
  DA reversal.
- **Why:** this is the bias Amendment 2 describes. DA reweights by correctness, so an
  accuracy gap alone moves it. It is why compare and gate use excess ECE since
  1.0.0rc3. DA and IA appear in results.md as diagnostics only ([L89](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L89)).

## Q1b. Self-consistency vs verbalized confidence (same model, same examples)

**F1b: 9 tests, 1 separated** ([L160](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L160)). On Aegis, gpt-oss-120b's verbalized confidence is
better calibrated than its self-consistency: excess-ECE gap −0.067 [−0.104, −0.030],
Holm p 0.0135 ([L139](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L139)). The other 8 pairs are not separated ([L136–L144](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L136-L144)).

**Sensitivity checks**
- **S1: that one rejection doesn't survive.** Without the pilot-seen examples, the same
  pair gives −0.058 [−0.101, −0.016] with Holm p 0.090: not separated ([L301](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L301)). F1b has 0
  rejections ([L322](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L322)).
- **S5:** the rejection stays ([L577](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L577), [L598](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L598)).
- **S2, MT-Bench at vote level:** gpt-oss-120b's verbalized confidence is separated
  there (better than self-consistency), with n = 71 votes ([L417](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L417)). At the primary
  comparison level it isn't, with n = 28 ([L143](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L143)).
- **Sample sizes are small:** the self-consistency halves have 77 (Banking77), 100
  (Aegis) and 28 (MT-Bench) units. Q1b mostly says "not separated at this sample size".

## Q2. Do the pre-registered guarantees hold on the test halves?

**7 of 26 configurations certify a threshold; 19 certify nothing** (coverage 0, [L197](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L197)).

**The 7 that certify** (F2: 7 tests, 0 rejected, [L195](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L195)): no evidence of a violation.

| configuration | test coverage | test risk | target α | line |
|---|---|---|---|---|
| Banking77 gpt-oss-120b, verbalized | 44.8% | 0.058 | 0.10 | [L168](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L168) |
| Banking77 classic | 94.4% | 0.094 | 0.10 | [L174](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L174) |
| Aegis classic | 40.0% | 0.090 | 0.10 | [L183](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L183) |
| MT-Bench gpt-oss-120b, verbalized | 51.0% | 0.156 | 0.25 | [L184](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L184) |
| MT-Bench gpt-oss-120b, self-consistency | 82.1% | 0.261 [0.102, 0.484] | 0.25 | [L185](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L185) |
| Banking77 cascade gpt-oss-20b → gpt-oss-120b | 44.8% | 0.058 | 0.10 | [L189](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L189) |
| Banking77 cascade classic → gpt-oss-120b | 90.9% | 0.079 | 0.10 | [L190](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L190) |

**Point estimate above α.** MT-Bench gpt-oss-120b self-consistency is the only point
estimate above α, 1 of 26 ([L196](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L196)). That's on 23 acted comparisons, with exact-binomial p
0.53, so no evidence of a violation.

**Certifies nothing:** 19 configurations ([L197](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L197)), including every LLM on Aegis,
both signals, and Banking77 qwen3.8-27b and gpt-oss-20b. In most of these the target is
reachable in principle: the conservative abstention floor is low ([L169–L182](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L169-L182)). Even
the most confident answers are wrong too often to show risk ≤ α with this many
calibration rows.

**Sensitivity checks**
- **S1:** 0 rejections; coverage moves by at most 1.4 points.
- **S2:** 0 rejections. gpt-oss-120b self-consistency's point estimate is 0.300 against
  α 0.25, with p 0.22 ([L436](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L436)).
- **S3, α = 1 − human agreement:** that configuration certifies nothing at α 0.077
  ([L469](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L469)).
- **S5:** 0 rejections.
- **S6, drift:** a qwen3.8-27b fingerprint change was flagged on Aegis from 2026-11-26
  ([L666](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L666)). The verbalized test calls all came before the change. The
  self-consistency samples partly came after it: on 2026-11-26, sc_test made 300 calls
  and sc_cal 69 ([L673–L674](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L673-L674)). The period table ([L712–L715](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L712-L715)) dates each decision by its
  first call, but the extra samples came later. So qwen3.8-27b's Aegis self-consistency
  results may mix fingerprints. No conclusion depends on it: qwen3.8-27b certifies
  nothing on Aegis either way ([L721–L722](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L721-L722)), and its Aegis Q1b pair is not separated
  ([L140](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L140)). No other model changed ([L653–L692](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L653-L692)).

**Classic's test sets are larger** than the LLMs': 770 vs 308 on Banking77, 500 vs 250
on Aegis. Q2 reports classic on its own test half. *(check)* The LLM test ids are a
subset of classic's on both datasets, so the restricted figures are directly
comparable:

| classic at its λ̂ | rows | coverage | risk |
|---|---|---|---|
| Banking77, all classic test rows | 770 | 94.4% [92.6%, 95.9%] | 0.094 [0.073, 0.117] |
| Banking77, LLM test ids only | 308 | 95.5% [92.5%, 97.5%] | 0.092 [0.061, 0.131] |
| Aegis, all classic test rows | 500 | 40.0% [35.7%, 44.4%] | 0.090 [0.054, 0.139] |
| Aegis, LLM test ids only | 250 | 40.8% [34.6%, 47.2%] | 0.069 [0.028, 0.136] |

## Q3. How much can be automated at the target?

Each cascade's coverage is in the Q2 table, and the act / ask / escalate shares are at
[L205–L209](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L205-L209).

**Banking77 classic → gpt-oss-120b**
- **Shares:** classic acts on 90.9%, and 9.1% go to a human ([L206](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L206)).
- **Risk:** 0.079 on what's acted on.
- **Cost:** $0.000011 per decision at list price, against $0.000188 for the other
  Banking77 cascade, gpt-oss-20b → gpt-oss-120b ([L205](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L205)).
- **Baselines:** always the cheap model 0.117 risk, always the strong one 0.172; random
  routing at equal cost 0.122.
- **Stage 2 never acts.** Its threshold is "none" ([L190](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L190)), so classic certifies alone
  here, at λ̂ 0.521.

**Banking77 gpt-oss-20b → gpt-oss-120b is gpt-oss-120b alone** ([L189](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L189) vs [L168](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L168)).
*(check)* The reason:
- The two calibration halves have the same 308 ids.
- gpt-oss-20b certifies nothing at δ = 0.1 or at the cascade's δ/2 = 0.05, so stage 1
  never acts.
- gpt-oss-120b then calibrates on all 308 rows. It gets λ̂ 0.921 at δ/2 = 0.05, the
  same as alone at δ = 0.1.
- So the routing is gpt-oss-120b alone: 138 of 308 acted on, 8 errors.
- In the table, its 44.8% shows as "ask", because stage 2 acted. "Act" is stage 1.

**Aegis classic → gpt-oss-120b certifies nothing, while classic alone certifies 40%.**
*(check)* It is not the δ split:
- A cascade calibrates only on ids that every stage has. Here that is the 250
  calibration ids shared with gpt-oss-120b, not classic's own 500.
- On those 250 ids, classic certifies nothing even at the full δ = 0.1. Its
  base-rate risk is 0.232 there, against 0.186 on its 500.
- Its confident rows are less accurate there:
  - conf ≥ 0.875: 7 errors in 102 rows (0.069), against 9 in 178 (0.051) on its own 500;
  - conf ≥ 0.95: 4 in 57 (0.070), against 4 in 94 (0.043).
- With fewer rows and a higher error rate, no threshold passes the test.
- On its own 500 rows, halving δ only moves λ̂ from 0.875 to 0.895.
- gpt-oss-120b, as stage 2 on the same 250 ids at δ/2, certifies nothing either.

**The lesson, in plain words:** a cascade can only calibrate on the rows every stage
shares. Adding a stage that has fewer labelled rows shrinks the calibration set for all
stages. A model that certifies on its own can then certify nothing inside the cascade.
Before building a cascade, label enough rows that every stage has seen.

**Other Aegis cascades:** both LLM → LLM cascades escalate 100% ([L207](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L207), [L208](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L208)).

**Sensitivity checks**
- **S4, disjoint calibration:** gpt-oss-20b → gpt-oss-120b certifies nothing ([L493](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L493)),
  because gpt-oss-120b then calibrates on half the rows. Classic → gpt-oss-120b is
  unchanged at 90.9% ([L494](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L494)).
- **S1:** 90.6% and 46.2% for the two Banking77 cascades ([L367–L368](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L367-L368)).

## Q4. Do thresholds transfer across models?

**F4 shrank from the 20 planned pairs to 3 tests** ([L219](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L219)). A pair is tested only if its
source model A certifies a threshold, and 17 sources certify nothing. That covers every
Aegis pair, and every pair starting from qwen3.8-27b or gpt-oss-20b. 1 of the 3 is
rejected.

| pair | acted | risk on B | test result | line |
|---|---|---|---|---|
| Banking77 gpt-oss-120b → qwen3.8-27b (λ̂_A 0.92) | 95.5% of B's test rows | 0.201 [0.156, 0.251], against α 0.10 | rejected, Holm p < 0.0001: evidence of a violation. B certifies nothing on its own. | [L215](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L215) |
| Banking77 gpt-oss-120b → gpt-oss-20b | 48.7% | 0.067 [0.032, 0.119] | no evidence of a violation, p 0.94 | [L216](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L216) |
| MT-Bench gpt-oss-120b → qwen3.8-27b | 91.2% | 0.266 [0.209, 0.330], point estimate above α 0.25 | not rejected at the comparison level, Holm p 0.63 | [L217](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L217) |

**Sensitivity checks**
- **S2, at vote level:** the MT-Bench pair is rejected, risk 0.320 [0.276, 0.367], p
  0.0007 ([L456](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L456)).
- **S1:** the same single rejection, risk 0.196 ([L377](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L377), [L381](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L381)).
- **Exploratory, unadjusted, not pre-registered** ([L841–L847](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L841-L847)): classic's threshold
  applied to each LLM gives risk 0.152–0.220 on every pair, against α 0.10.

## Exploratory, not pre-registered: direction of miscalibration

Excess ECE (Q1) says how far a decider is from calibrated, not in which direction. This
table gives mean confidence minus accuracy on the test half, for each Q1 decider. It
uses the same units as the per-decider table ([L119–L130](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L119-L130)), where errors count as wrong
with confidence 0.
- **The interval:** a 95% percentile bootstrap, 2,000 resamples, seed 0, MT-Bench
  resampled by question.
- **Method:** computed after the analysis, read-only, with the analysis-v1 code on the
  saved runs.
- **No tests and no p-values.** A positive gap means confidence above accuracy on
  average.

| dataset | decider | n | mean confidence | accuracy | confidence − accuracy [95% CI] |
|---|---|---|---|---|---|
| Banking77 | gpt-oss-120b | 308 | 0.930 | 0.828 | +0.102 [+0.062, +0.141] |
| Banking77 | qwen3.8-27b | 308 | 0.949 | 0.769 | +0.180 [+0.136, +0.224] |
| Banking77 | gpt-oss-20b | 308 | 0.911 | 0.789 | +0.122 [+0.080, +0.167] |
| Banking77 | classic | 770 | 0.876 | 0.875 | +0.001 [−0.018, +0.020] |
| Aegis | gpt-oss-120b | 250 | 0.947 | 0.824 | +0.123 [+0.081, +0.168] |
| Aegis | qwen3.8-27b | 250 | 0.982 | 0.848 | +0.134 [+0.092, +0.179] |
| Aegis | gpt-oss-20b | 250 | 0.959 | 0.812 | +0.147 [+0.107, +0.193] |
| Aegis | gpt-oss-safeguard-20b | 250 | 0.938 | 0.816 | +0.122 [+0.077, +0.167] |
| Aegis | classic | 500 | 0.798 | 0.792 | +0.006 [−0.029, +0.039] |
| MT-Bench | gpt-oss-120b | 239 | 0.874 | 0.674 | +0.200 [+0.147, +0.256] |
| MT-Bench | qwen3.8-27b | 239 | 0.965 | 0.695 | +0.270 [+0.210, +0.333] |
| MT-Bench | classic | 239 | 0.483 | 0.569 | −0.086 [−0.165, −0.007] |

**LLMs:** every interval is above 0, so they are overconfident on average
(exploratory), by 0.10–0.27.

**Classic:**
- On Banking77 and Aegis its intervals include 0.
- On MT-Bench, where it sees only answer lengths, its mean confidence is below its
  accuracy and the interval is below 0.

## Caveats

- **Classic is trained in-domain, and the LLMs are zero-shot.**
  - Banking77 and Aegis: TF-IDF + logistic regression on each dataset's own train split,
    temperature-scaled by cross-validation within it (docs/deciders.md,
    docs/datasets.md).
  - MT-Bench: answer lengths only.
  - Its good calibration and certification are what in-domain training plus temperature
    scaling buy. They don't show that a small model "understands" the task better.
- **Different test sizes.** Classic is reported on 770 / 500 test rows and the LLMs on
  308 / 250. The *(check)* table under Q2 gives classic on the LLM ids. Paired tests
  (Q1, Q4) always use the shared ids.
- **F4 has only 3 tests**, because most sources certify nothing (Q4). The transfer
  question is answered for gpt-oss-120b as the source only.
- **Small self-consistency samples:** 77 / 100 / 28 units. Their non-separations are
  weak evidence either way.
- **Sparse verbalized confidence:** 3–14 distinct values per LLM ([L119–L129](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L119-L129)). Thresholds
  can only fall between those values.
- **Banking77 registration.** Its target was registered 6 min 49 s after the first
  Banking77 pilot calls, so it isn't a clean pre-registration ([L7](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L7), docs/guarantees.md).
- **Pre-analysis notes** (docs/pre-analysis-notes.md):
  - **Nine study runs came from a working tree with uncommitted changes.** Re-parsing
    every stored response with study-v3 found no mismatch. The code diff to study-v3 is
    empty, and the prompt-token offsets match. The prompts themselves can't be checked
    from the saved data. The runs are kept and disclosed.
  - **"Deviations from the plan: none" ([L9](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L9)) is incomplete.** The plan promised an HTML
    report, and the analysis-v1 script doesn't write one. That's a deviation, recorded
    in the notes.
  - **The free baselines were re-run from the cache** 16 min after the plan froze
    (Amendment 2).

## What this means in practice

These describe this study's three tasks and four models. They are not general laws.

- **Re-calibrate when you change models.** A threshold certified for gpt-oss-120b,
  applied to qwen3.8-27b, acted on 95.5% of Banking77 queries at risk 0.201, twice the
  0.10 target (Q4, [L215](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L215)). On its own, qwen3.8-27b certifies nothing. Every transfer
  from classic also overshot α (exploratory, unadjusted). A threshold belongs to the model, prompt and
  data it was fitted on. `ask-or-act thresholds` on the new model's own calibration
  data is the safe step, and `ask-or-act gate` catches a coverage or certification loss
  in CI.
- **A cheap in-domain model works well as the first stage.**
  - On Banking77, classic → gpt-oss-120b acted on 90.9% at risk 0.079, for about 6% of
    the other cascade's cost per decision (Q3, [L205–L206](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L205-L206)).
  - gpt-oss-120b alone acted on 44.8%.
  - It depends on enough calibration data for the first stage. On Aegis the same design
    certified nothing on the 250 shared calibration rows, though classic alone certified
    40% on 500 (Q3).
- **Verbalized confidence from these LLMs is poorly calibrated, and overconfident on
  average (exploratory).** Every LLM has excess ECE of 0.08–0.25 (Q1, [L119–L129](https://github.com/samadarsh/ask-or-act/blob/980c360582f8ba881e699e8da180f6289443c1de/docs/results.md#L119-L129)), and
  its mean confidence exceeds its accuracy by 0.10–0.27 (exploratory table above). Most
  certify nothing at the targets. Use their
  verbalized scores only after calibrating on labelled data. Don't use them as
  probabilities as they are.
