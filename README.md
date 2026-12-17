# preference-tuning-dpo-starter-kit

**Direct Preference Optimization (DPO) implemented from scratch in numpy — the loss, its hand-written gradients, a frozen reference model, and a beta sweep that prices exactly how far the policy drifts for each point of preference accuracy.**

This is a personal, open-source learning project (Track C #2, after `lora-finetune-eval-kit`): my first hands-on build with a preference-based training objective, written to understand the loss mechanics on the inside — implicit rewards, the reference-model anchor, and what beta actually trades — rather than to call a framework and watch it happen. Everything runs on CPU in about 25 seconds.

> **Synthetic data only.** Every ticket is generated from templates by a seeded generator. No real tickets, no real user text, no personal data.

## The toy setup, stated plainly

The "policy" in this kit is **a tiny classifier's label distribution** (6,628 parameters, 4 support-ticket intents), and preference pairs are *(prompt, chosen label, rejected label)* triples over that distribution. That is a **toy setup for learning the loss mechanics** — it is not preference learning over generated text, and the KL reported here is KL divergence **on the 4-label distribution only**, the toy analogue of the sequence-level KL control in real DPO.

The model, featurisation, and data generator are **vendored from the sibling kit** `lora-finetune-eval-kit` (same code, same seeds, same planted shift), so the two kits differ in the *training method*, not in the model or the data.

## What this does NOT demonstrate

Plainly, up front:

- **This is not aligning an LLM.** No language model is trained, aligned, or evaluated here; the policy is a 4-way classifier and the "generations" are labels.
- **It does not reproduce the DPO paper's results**, and it makes no claim about DPO on real preference data, real models, or real tasks.
- **It is not production or professional training experience.** It is a from-scratch study of the mechanics, with the gradient math verified against finite differences so the mechanics are provably the real ones.
- The reference model's features are a frozen hashed bag-of-words projection — a stand-in for a pretrained representation, not a pretrained transformer.

What it *does* demonstrate: the DPO loss (Rafailov et al., 2023) implemented and gradient-checked by hand, a frozen reference anchor, preference-pair construction with a disclosed rule, a beta sweep measuring preference accuracy / implicit reward margin / label-distribution KL / downstream accuracy together, and a beta → 0 sanity arm proving the loss is wired correctly.

## The experiment

A classifier is pretrained on a SOURCE support desk and frozen as the **reference**. The TARGET desk uses the same four intents (billing / technical / account / shipping) — but three phrases change meaning there:

| phrase | source intent | target intent |
|---|---|---|
| card declined | technical | billing |
| charged twice | technical | billing |
| locked out | technical | account |

Preference pairs are built from target-desk tickets with a deterministic, disclosed rule:

- **chosen** = the correct target-desk label;
- **rejected** = on shift-phrase tickets, the *source*-desk label (exactly the behaviour to un-teach); on all other tickets, the reference's most likely wrong label (its most plausible mistake).

240 train pairs, 320 held-out pairs, disjoint by seed. For each beta in {0, 0.1, 0.3, 0.5, 1.0}, a fresh copy of the reference is trained as the policy (full model, DPO loss, full-batch gradient descent, 600 epochs) and scored on the same held-out pairs, the target test split, and the source test split. All figures are mean ± std over 3 seeds.

**The beta = 0 arm is a sanity check, not a result:** at beta = 0 the DPO gradient is identically zero, so that policy must stay bit-identical to the reference with reward margin and KL flat at exactly 0 — and it does, on every seed. If the loss were mis-wired, this arm would move.

## Headline results (3 seeds)

The frozen reference first: preference accuracy **0.7500** (it wins every core pair and loses every shift pair), target accuracy 0.7500, source accuracy 1.0000.

| beta | preference acc | reward margin | log-ratio margin | KL (labels) | target acc | source acc |
|---|---|---|---|---|---|---|
| 0.0 (sanity) | 0.7500 ± 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7500 | 1.0000 |
| 0.1 | 0.9573 ± 0.0029 | 1.4237 | 14.2372 | 2.3417 | 0.6885 | 0.5052 |
| 0.3 | **0.9833** ± 0.0078 | 3.6817 | 12.2723 | 1.5600 | 0.8667 | 0.7021 |
| 0.5 | 0.9802 ± 0.0090 | 4.6727 | 9.3454 | 1.3979 | **0.8896** | 0.7344 |
| 1.0 | 0.9344 ± 0.0155 | 5.8305 | 5.8305 | 1.1421 | 0.8229 | 0.7625 |

Read honestly:

- **Beta prices drift, and the price is visible.** The log-ratio margin the policy has to earn to satisfy the loss falls as beta rises (14.24 → 5.83), and KL on the label distribution falls with it (2.34 → 1.14). The beta-scaled reward margin rises only because beta itself is the multiplier — both margins are printed so that isn't hidden.
- **Small beta is a genuine failure mode, reported as one.** At beta = 0.1 preference accuracy climbs to 0.957 while plain argmax target accuracy *falls below the untrained reference* (0.689 vs 0.750) and source accuracy collapses to 0.505. The pairwise objective only ever contrasts chosen against rejected; it does not protect the chosen label's absolute likelihood, and it says nothing about the other two labels, so probability mass leaks to a third label (on shift phrases the residual errors go to "account", a label no shift pair ever contrasts against "billing"). Satisfying the preference loss and keeping a good classifier are different things, and this kit's harness shows both numbers so the difference can't be hidden.
- **Mid betas are the sweet spot here.** Beta 0.3–0.5 recovers most of the target desk (0.87–0.89, from 0.75) at preference accuracy ~0.98 — but not all of it, and no beta reaches preference accuracy 1.00. Preference accuracy (0.98) also overstates plain accuracy (0.89): a pairwise win against one rejected label is not an argmax win against all labels.
- **The drift bill is more than the flipped slice.** Unlearning the old meanings should cost exactly the 25% of source tickets whose labels flipped (source accuracy 0.75, the line the sibling LoRA kit hit exactly). Every DPO arm lands *below* that line on source (0.51–0.76): preference training here does collateral damage the supervised fine-tune in the sibling kit did not. That contrast between the two kits is a finding, not a defect in either harness.
- **Integrity checks, all green:** the reference is bit-identical before/after every arm (SHA-256 over the weight bytes); the beta = 0 policy is bit-identical to the reference with margin and KL exactly 0; the hand-written DPO gradients match central finite differences to <1e-5 relative error on a deterministic sample of every weight matrix.

## Quickstart

```bash
pip install numpy
python3 demo.py                  # the full beta-sweep table, one run
python3 cli.py run               # same experiment via the CLI
python3 cli.py check             # integrity checks only (exit 0 = pass)
python3 -m unittest discover -s tests   # 19 tests, incl. the gradient check and the beta->0 sanity tests
python3 evals/run_evals.py       # 14 golden evals; writes evals/eval_report.json (byte-stable across runs)
```

## Layout

- `generator.py` — synthetic ticket generator, vendored from `lora-finetune-eval-kit`; the planted shift lives here, documented.
- `model.py` — the tiny classifier, vendored from the sibling kit (featurisation, MLP, cross-entropy pretraining).
- `preferences.py` — preference-pair construction: the chosen/rejected rule, disclosed in the docstring.
- `dpo.py` — the DPO loss, hand-derived gradients, training loop, and the preference/KL metrics.
- `pipeline.py` — the 3-seed beta-sweep experiment (pretrain → freeze → pair → train → score all splits).
- `metrics.py` — accuracy / macro-F1, no sklearn (vendored).
- `cli.py` / `demo.py` — entry points.
- `tests/` — unit tests incl. the finite-difference gradient check and the beta → 0 sanity tests.
- `evals/run_evals.py` — golden evals: exact pins for counts/checks/the sanity arm, tolerance bands for measured means.

## POC framing

- **Problem:** "preference-tune it" is usually a framework call; the mechanics that decide whether it worked — implicit rewards, the reference anchor, beta's drift price — stay invisible. And a single preference-accuracy number can look excellent while the underlying classifier quietly gets worse.
- **Success criteria, declared up front:** (1) the frozen reference shows the planted gap (preference 0.75, target 0.75, source 1.00); (2) the beta = 0 arm cannot move (bit-identical, margin/KL exactly 0), proving the loss wiring; (3) some beta lifts held-out preference accuracy above 0.95 *and* target accuracy above the reference; (4) drift is measured per beta (label-distribution KL + source accuracy), not assumed.
- **Result:** all four criteria met on the seeded data — see the table. The beta = 0.1 failure mode and the below-the-line source bill are reported as findings, not hidden as disappointments.

## References

- Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, 2023 (arXiv:2305.18290) — the loss implemented here.
- Sibling kit: `lora-finetune-eval-kit` — supervised LoRA fine-tuning on the same model family and the same planted shift (Hu et al., 2021, arXiv:2106.09685).
