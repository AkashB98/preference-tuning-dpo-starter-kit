"""Golden evals for preference-tuning-dpo-starter-kit.

Exact pins: parameter counts, split/pair sizes, the frozen-reference
check, and the beta=0 sanity arm (margin and KL exactly 0 — those hold
by construction, because the beta=0 gradient is identically zero).
Tolerance pins: the measured means across 3 seeds, asserted as bands —
a point value would be noise dressed as precision.

Also writes eval_report.json next to this file. The report is built
only from rounded, deterministically ordered values, so it is
byte-stable across runs (verified: run twice, compare md5).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline

TOL = 0.02
CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


R = pipeline.run_experiment()
B = R["betas"]
REF = R["reference"]


@case("param count exact: policy = reference = 6628")
def _():
    assert R["base_params"] == 6628
    for v in B.values():
        assert v["trainable_params"] == 6628


@case("split/pair sizes exact: 690 source-train, 240 train pairs, 320 test pairs")
def _():
    assert R["sizes"] == {"source_train": 690, "train_pairs": 240,
                          "test_pairs": 320, "source_test": 320}


@case("reference stayed frozen through every beta arm (all seeds)")
def _():
    assert R["checks"]["reference_frozen"] is True


@case("beta=0 sanity: policy is bit-identical to the reference (all seeds)")
def _():
    assert R["checks"]["beta0_policy_is_reference"] is True


@case("beta=0 sanity: reward margin and KL stay flat at exactly 0")
def _():
    assert B[0.0]["reward_margin"]["mean"] == 0.0
    assert B[0.0]["kl_label_distribution"]["mean"] == 0.0
    assert B[0.0]["preference_accuracy"]["mean"] == REF["preference_accuracy"]


@case("BEFORE: reference preference accuracy 0.75 (wins core, loses every shift pair)")
def _():
    assert abs(REF["preference_accuracy"] - 0.75) <= TOL, REF


@case("BEFORE: reference target accuracy 0.75, source accuracy 1.00")
def _():
    assert abs(REF["target_accuracy"] - 0.75) <= TOL, REF
    assert abs(REF["source_accuracy"] - 1.0) <= TOL, REF


@case("AFTER beta=0.5: held-out preference accuracy >= 0.95")
def _():
    m = B[0.5]["preference_accuracy"]["mean"]
    assert m >= 0.95, m


@case("AFTER beta=0.5: target accuracy in [0.84, 0.94] (learns most, not all)")
def _():
    m = B[0.5]["target_accuracy"]["mean"]
    assert 0.84 <= m <= 0.94, m


@case("AFTER beta=0.5: implicit reward margin > 3 (beta-scaled log-ratio gap)")
def _():
    m = B[0.5]["reward_margin"]["mean"]
    assert m > 3.0, m


@case("drift is priced by beta: KL(beta=0.1) > KL(beta=1.0) on the label distribution")
def _():
    assert (B[0.1]["kl_label_distribution"]["mean"]
            > B[1.0]["kl_label_distribution"]["mean"])


@case("honest negative: beta=0.1 target accuracy < beta=0.5 (drift damages argmax)")
def _():
    assert (B[0.1]["target_accuracy"]["mean"]
            < B[0.5]["target_accuracy"]["mean"])


@case("beta=1.0 is the most conservative trained arm on source accuracy")
def _():
    src = {b: B[b]["source_accuracy"]["mean"] for b in (0.1, 0.3, 0.5, 1.0)}
    assert src[1.0] == max(src.values()), src


@case("preference accuracy never reaches 1.00 at any beta (no saturation claim)")
def _():
    for b in (0.1, 0.3, 0.5, 1.0):
        assert B[b]["preference_accuracy"]["mean"] < 1.0, b


def _report(results):
    betas = {}
    for beta, v in B.items():
        betas[str(beta)] = {
            key: (val if not isinstance(val, dict)
                  else {"mean": val["mean"], "std": val["std"]})
            for key, val in v.items()
        }
    return {
        "experiment": "dpo-beta-sweep",
        "n_seeds": R["n_seeds"],
        "base_params": R["base_params"],
        "sizes": R["sizes"],
        "reference": {k: round(v, 4) for k, v in REF.items()},
        "betas": betas,
        "checks": R["checks"],
        "evals": [{"name": name, "passed": ok} for name, ok in results],
        "summary": f"{sum(ok for _n, ok in results)}/{len(results)} evals passed",
    }


def main():
    results = []
    failed = 0
    for name, fn in CASES:
        try:
            fn()
            results.append((name, True))
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            results.append((name, False))
            print(f"FAIL  {name}  -> {e}")
    report_path = Path(__file__).resolve().parent / "eval_report.json"
    with open(report_path, "w") as f:
        json.dump(_report(results), f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"\n{len(CASES) - failed}/{len(CASES)} evals passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
