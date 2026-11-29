# How often the gate fails falsely, and what it catches

`scripts/gate_simulation.py` (re-run 2026-11-29 UTC with the excess-ECE calibration check, 296 s on 11 cores; first run 2026-11-24 with the ACE DA check) draws pairs of
predictions files from known models and runs the real gate (`gate.run_gate`) on each.

**Setup.**
- Each file has 2,000 items, split into 1,000 calibration and 1,000 test by the hashed
  split. Each gate run uses 1,000 bootstrap resamples, at level 0.05 and the default
  tolerances unless stated.
- Items have a difficulty p ~ Beta(5, 1) shared by both files, so the files are paired
  the way real ones are.
- A model is right with probability p + shift. Its confidence is
  logit(conf) = logit(p + shift) + bias + N(0, 0.35²). In the two "both calibrated"
  scenarios the noise is 0, so conf = p + shift exactly: both models are perfectly
  calibrated and only their accuracy differs.
- Rates come with Wilson 95% intervals.

| scenario | runs | accuracy | calibration | coverage | certified | any paired check | gate FAIL | strict FAIL |
|---|---|---|---|---|---|---|---|---|
| null (same model, default tolerances) | 400 | 0.2% (0.0–1.4) | 0.0% (0.0–1.0) | 0.8% (0.3–2.2) | 0.0% (0.0–1.0) | 1.0% (0.4–2.5) | 1.0% (0.4–2.5) | 99.0% (97.5–99.6) |
| boundary (same model, all tolerances 0) | 400 | 1.5% (0.7–3.2) | 1.5% (0.7–3.2) | 1.8% (0.9–3.6) | 0.2% (0.0–1.4) | 4.5% (2.9–7.0) | 4.5% (2.9–7.0) | 100.0% (99.0–100.0) |
| accuracy at −1 point (the tolerance) | 400 | 2.2% (1.2–4.2) | 0.0% (0.0–1.0) | 6.0% (4.1–8.8) | 3.0% (1.7–5.2) | 8.0% (5.7–11.1) | 8.2% (5.9–11.4) | 99.8% (98.6–100.0) |
| more accurate (+4 points), both calibrated | 400 | 0.0% (0.0–1.0) | 0.0% (0.0–1.0) | 0.0% (0.0–1.0) | 0.0% (0.0–1.0) | 0.0% (0.0–1.0) | 0.0% (0.0–1.0) | 63.5% (58.7–68.1) |
| more accurate (+4 points), both calibrated, calibration tolerance 0 | 400 | 0.0% (0.0–1.0) | 2.8% (1.5–4.9) | 0.0% (0.0–1.0) | 0.0% (0.0–1.0) | 2.8% (1.5–4.9) | 2.8% (1.5–4.9) | 95.8% (93.3–97.3) |
| power: accuracy −4 points | 200 | 44.5% (37.8–51.4) | 0.0% (0.0–1.9) | 77.5% (71.2–82.7) | 72.5% (65.9–78.2) | 83.5% (77.7–88.0) | 83.5% (77.7–88.0) | 100.0% (98.1–100.0) |
| power: overconfident (bias +0.4) | 200 | 0.0% (0.0–1.9) | 5.0% (2.7–9.0) | 1.5% (0.5–4.3) | 0.0% (0.0–1.9) | 6.5% (3.8–10.8) | 6.5% (3.8–10.8) | 100.0% (98.1–100.0) |
| power: overconfident (bias +0.8) | 200 | 0.0% (0.0–1.9) | 85.5% (80.0–89.7) | 2.0% (0.8–5.0) | 0.0% (0.0–1.9) | 85.5% (80.0–89.7) | 85.5% (80.0–89.7) | 100.0% (98.1–100.0) |
| power: noisier confidence (σ 0.35 → 1.2) | 200 | 0.0% (0.0–1.9) | 79.5% (73.4–84.5) | 32.0% (25.9–38.8) | 16.0% (11.6–21.7) | 86.0% (80.5–90.1) | 86.0% (80.5–90.1) | 100.0% (98.1–100.0) |

Inconclusive rates (these pass unless strict):

| scenario | accuracy | calibration | coverage |
|---|---|---|---|
| null (same model, default tolerances) | 81.2% | 52.5% | 85.5% |
| boundary (same model, all tolerances 0) | 94.8% | 91.8% | 91.0% |
| accuracy at −1 point (the tolerance) | 91.5% | 49.2% | 88.8% |
| more accurate (+4 points), both calibrated | 7.0% | 48.2% | 24.0% |
| more accurate (+4 points), both calibrated, calibration tolerance 0 | 6.5% | 91.8% | 24.0% |
| power: accuracy −4 points | 55.5% | 53.0% | 22.5% |
| power: overconfident (bias +0.4) | 84.0% | 92.5% | 88.0% |
| power: overconfident (bias +0.8) | 86.5% | 14.5% | 83.5% |
| power: noisier confidence (σ 0.35 → 1.2) | 83.0% | 20.5% | 67.0% |

## What it shows

1. **When nothing changed, the gate failed falsely 1.0% of the time** (0.4–2.5%).
2. **On the boundary of H0 the family stays at the promised level.** Here every
   tolerance is 0 and the models are identical, the hardest case for a test's size.
   The paired checks failed together 4.5% of the time (2.9–7.0%), against the 5% that
   Holm guarantees. Each check alone failed 1.5–1.8%. That includes coverage, whose
   bootstrap refits thresholds and is only approximately valid: here it held its
   level.
3. **A more accurate, equally well calibrated model is not called worse calibrated.**
   The new model is 4 points more accurate and both are perfectly calibrated:

   | calibration check | default tolerance: gate FAIL | strict FAIL | calibration tolerance 0: calibration FAIL |
   |---|---|---|---|
   | ACE DA view (until 2026-11-29) | 0.8% (0.3–2.2) | 89.8% (86.4–92.4) | **23.2%** (19.4–27.6) |
   | excess ECE (now) | 0.0% (0.0–1.0) | 63.5% (58.7–68.1) | **2.8%** (1.5–4.9) |

   Under DA a calibrated model looks miscalibrated when accuracies differ, and the more
   accurate one looks worse (docs/analysis-plan.md, Amendment 2). With no tolerance to
   absorb that, DA failed this improvement 23% of the time, more than four times the
   5% allowed. The excess-ECE check fails it 2.8%, within 5%. The remaining strict
   FAILs (63.5%) are inconclusive results, mostly calibration (48%) and coverage
   (24%): 1,000 test rows can't show a 0.02 tolerance is met (item 7).
4. **Tango's lower tail is valid at the margin.** With the new model exactly 1 point
   less accurate (the default tolerance), the accuracy check failed 2.2% (1.2–4.2%),
   at or below 5%. The paper simulates only the upper tail (Tango 1998, Table II).
5. **A drop of exactly the tolerance fails the whole gate 8.2% of the time** (5.9–11.4).
   That is more than 5%, and it isn't a broken test: a model that is 1 point less
   accurate also covers less at the same α. The coverage check (6.0%) and the
   certification check (3.0%) respond to that real change. Certification has no
   tolerance, because "the baseline is certified and the new file isn't" is a fact,
   not an estimate.
6. **Power.** With 1,000 test rows, the gate caught:
   - a 4-point accuracy drop 83.5% of the time. Accuracy alone caught only 44.5%; the
     drop also costs coverage and certification;
   - equal accuracy with overconfidence of bias +0.8 85.5% of the time (84.5% with the
     DA check), through the calibration check;
   - equal accuracy with mild overconfidence, bias +0.4, only 6.5% of the time (DA:
     11.0%, 7.4–16.1; the intervals overlap). Its ECE gap is close to the 0.02
     tolerance, and the check fails only when the gap is shown to *exceed* the
     tolerance. A smaller calibration tolerance or more rows would catch it;
   - noisier confidence 86% of the time (89% with DA).
7. **Strict mode needs large files or wide tolerances.** It failed 99.0% of null runs.
   With ~1,000 test rows, one accuracy difference has an SD of about 1.6 points, wider
   than the 1-point tolerance. So "shown within the tolerance" is rarely possible, and
   most checks are inconclusive. Turn on `strict` only when the inconclusive rate on
   your own data is low, for example with 10,000+ test rows or tolerances of a few
   points.

The DA rows in item 3 are from the same script and seeds, run on the DA check on
2026-11-29 before it was replaced. The DA numbers for bias +0.4 also come from that run;
the other DA comparisons are from the 2026-11-24 run.

## Run time

One gate run on two 2,000-row files with 2,000 resamples, refitting both thresholds
in every resample, takes about 1.3 s (1.7 s with the earlier DA check). That is `tests/fixtures/predictions/` on an
Apple-silicon laptop. Each refit uses `guarantees.fixed_sequence.FastFit`, which gives
the same thresholds as `multi_start` (tested), with 2,000 refits taking 0.15 s.
