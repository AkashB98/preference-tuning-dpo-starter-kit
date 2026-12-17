"""The full experiment, run over 3 seeds: pretrain -> freeze a
reference -> build preference pairs -> DPO-train one policy per beta
-> score every policy on the SAME held-out splits.

Per beta, reported (mean +/- std across seeds):
- held-out preference accuracy, implicit reward margin, and
  KL(policy || reference) on the label distribution (dpo.py);
- target accuracy (did preference training teach the new desk?);
- source accuracy (the drift bill: what it cost the original desk).
  On source data the flipped phrases are *supposed* to be unlearned,
  so 0.75 — not 1.00 — is the "only the flipped slice was lost" line.

beta = 0.0 is the sanity arm: the DPO gradient is identically zero
there, so its policy must remain bit-identical to the reference, with
reward margin and KL exactly 0. The pipeline asserts the bit-identity
per seed and reports it as a check, not a result.

Deterministic: fixed seeds, full-batch gradient descent, stable
hashing. Only parameter counts and the beta=0 check are exact by
construction; everything else is a measured mean over seeds.
"""
import copy

import numpy as np

import dpo
import generator
import metrics
import model as M
import preferences

BETAS = (0.0, 0.1, 0.3, 0.5, 1.0)
SEEDS = (1, 2, 3)
PRETRAIN_EPOCHS = 300
PRETRAIN_LR = 0.5
DPO_EPOCHS = 600
DPO_LR = 1.0
METRIC_KEYS = ("preference_accuracy", "reward_margin", "logratio_margin",
               "kl_label_distribution", "target_accuracy", "source_accuracy")


def _xy(tickets, proj):
    feats = M.featurize([t["text"] for t in tickets], proj)
    y = np.array([generator.INTENT_ID[t["intent"]] for t in tickets])
    return feats, y


def _run_seed(seed):
    proj = M.make_projection()
    src_x, src_y = _xy(generator.source_train(seed=100 + seed), proj)
    srctest_x, srctest_y = _xy(generator.source_test(seed=500 + seed), proj)
    tgt_tickets = generator.target_test(seed=300 + seed)
    test_x, test_y = _xy(tgt_tickets, proj)

    reference = M.BaseModel()
    M.train_base(reference, src_x, src_y, epochs=PRETRAIN_EPOCHS, lr=PRETRAIN_LR)
    ref_hash = reference.weights_hash()

    train_feats, tr_chosen, tr_rejected, _ = preferences.build_pairs(
        generator.target_train(seed=200 + seed), reference, proj)
    test_feats, te_chosen, te_rejected, _ = preferences.build_pairs(
        tgt_tickets, reference, proj)

    out = {"base_params": reference.param_count(), "betas": {}}
    beta0_identical = True
    for beta in BETAS:
        policy = copy.deepcopy(reference)
        if beta > 0.0:
            dpo.train_dpo(policy, reference, train_feats, tr_chosen,
                          tr_rejected, beta, epochs=DPO_EPOCHS, lr=DPO_LR)
        if beta == 0.0:
            beta0_identical = beta0_identical and (
                policy.weights_hash() == ref_hash)
        pm = dpo.preference_metrics(policy, reference, test_feats,
                                    te_chosen, te_rejected, beta)
        out["betas"][beta] = {
            **pm,
            "target_accuracy": metrics.accuracy(
                test_y, M.predict(policy, test_x, None)),
            "source_accuracy": metrics.accuracy(
                srctest_y, M.predict(policy, srctest_x, None)),
            "trainable_params": policy.param_count(),
        }
    out["checks"] = {
        "reference_frozen": reference.weights_hash() == ref_hash,
        "beta0_policy_is_reference": beta0_identical,
    }
    out["reference"] = {
        "preference_accuracy": dpo.preference_metrics(
            reference, reference, test_feats, te_chosen, te_rejected,
            beta=1.0)["preference_accuracy"],
        "target_accuracy": metrics.accuracy(
            test_y, M.predict(reference, test_x, None)),
        "source_accuracy": metrics.accuracy(
            srctest_y, M.predict(reference, srctest_x, None)),
    }
    out["sizes"] = {"source_train": len(src_y), "train_pairs": len(tr_chosen),
                    "test_pairs": len(te_chosen),
                    "source_test": len(srctest_y)}
    return out


def run_experiment(seeds=SEEDS):
    runs = [_run_seed(s) for s in seeds]
    agg = {"n_seeds": len(runs), "base_params": runs[0]["base_params"],
           "sizes": runs[0]["sizes"], "betas": {},
           "reference": runs[0]["reference"],
           "checks": {k: all(r["checks"][k] for r in runs)
                      for k in runs[0]["checks"]}}
    for beta in BETAS:
        agg["betas"][beta] = {
            "trainable_params": runs[0]["betas"][beta]["trainable_params"]}
        for key in METRIC_KEYS:
            vals = np.array([r["betas"][beta][key] for r in runs])
            agg["betas"][beta][key] = {"mean": round(float(vals.mean()), 4),
                                       "std": round(float(vals.std()), 4)}
    return agg
