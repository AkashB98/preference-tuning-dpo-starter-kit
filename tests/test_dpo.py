import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dpo
import generator
import metrics
import model as M
import pipeline
import preferences


def _pairs(seed=999, n_tickets=None):
    proj = M.make_projection()
    reference = M.BaseModel()
    tickets = generator.target_train(seed=seed)
    if n_tickets:
        tickets = tickets[:n_tickets]
    return preferences.build_pairs(tickets, reference, proj) + (reference, proj)


class TestPairConstruction(unittest.TestCase):
    def test_shift_pairs_reject_the_source_label(self):
        feats, chosen, rejected, shift, _ref, _proj = _pairs()
        self.assertTrue(shift.any())
        for i in np.where(shift)[0]:
            # Every shift phrase's source label is "technical" (id 1).
            self.assertEqual(rejected[i], generator.INTENT_ID["technical"])
            self.assertNotEqual(chosen[i], rejected[i])

    def test_core_pairs_reject_a_wrong_label(self):
        _f, chosen, rejected, shift, _ref, _proj = _pairs()
        core = ~shift
        self.assertTrue(core.any())
        self.assertTrue((rejected[core] != chosen[core]).all())

    def test_chosen_is_always_the_target_label(self):
        proj = M.make_projection()
        tickets = generator.target_train(seed=42)
        _f, chosen, _r, _s = preferences.build_pairs(
            tickets, M.BaseModel(), proj)
        expect = np.array([generator.INTENT_ID[t["intent"]] for t in tickets])
        self.assertTrue((chosen == expect).all())

    def test_pair_split_sizes(self):
        self.assertEqual(len(generator.target_train()), 240)
        self.assertEqual(len(generator.target_test()), 320)


class TestDPOMath(unittest.TestCase):
    def test_log_softmax_is_a_distribution(self):
        logits = np.random.default_rng(0).normal(size=(7, 4))
        p = np.exp(M.log_softmax(logits))
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0))

    def test_gradient_check_finite_differences(self):
        """Hand-derived DPO backprop vs central finite differences.

        Checked on a deterministic sample of entries from every weight
        matrix and bias (the full 6,628-entry sweep would be slow and
        adds no information — the sibling kit checks its full adapter).
        """
        feats, chosen, rejected, _s, reference, _p = _pairs(n_tickets=24)
        ref_logp = M.log_probs(reference, feats)
        policy = M.BaseModel()
        rng = np.random.default_rng(5)
        for attr in ("W1", "b1", "W2", "b2"):
            w = getattr(policy, attr)
            setattr(policy, attr, w + rng.normal(0, 0.1, w.shape))
        beta = 0.3
        _, grads = dpo.dpo_loss_and_grads(
            policy, ref_logp, feats, chosen, rejected, beta)
        eps = 1e-6
        pick = np.random.default_rng(0)
        for attr, grad in zip(("W1", "b1", "W2", "b2"), grads):
            mat = getattr(policy, attr)
            flat = list(range(mat.size))
            for flat_idx in pick.choice(flat, size=min(30, mat.size),
                                        replace=False):
                idx = np.unravel_index(int(flat_idx), mat.shape)
                orig = mat[idx]
                mat[idx] = orig + eps
                lp = dpo.dpo_loss(policy, ref_logp, feats, chosen,
                                  rejected, beta)
                mat[idx] = orig - eps
                lm = dpo.dpo_loss(policy, ref_logp, feats, chosen,
                                  rejected, beta)
                mat[idx] = orig
                num = (lp - lm) / (2 * eps)
                rel = abs(num - grad[idx]) / max(1.0, abs(grad[idx]))
                self.assertLess(rel, 1e-5,
                                f"{attr}{idx}: numeric {num} vs {grad[idx]}")

    def test_beta_zero_gradient_is_identically_zero(self):
        feats, chosen, rejected, _s, reference, _p = _pairs(n_tickets=24)
        ref_logp = M.log_probs(reference, feats)
        loss, grads = dpo.dpo_loss_and_grads(
            M.BaseModel(), ref_logp, feats, chosen, rejected, beta=0.0)
        self.assertAlmostEqual(loss, float(np.log(2.0)), places=12)
        for g in grads:
            self.assertTrue((g == 0.0).all())

    def test_beta_zero_training_cannot_move_the_policy(self):
        """The beta -> 0 sanity check: with no gradient, reward margin
        and KL stay flat at exactly 0 and the policy stays the
        reference, bit for bit."""
        feats, chosen, rejected, _s, reference, _p = _pairs()
        policy = copy.deepcopy(reference)
        before = dpo.preference_metrics(policy, reference, feats,
                                        chosen, rejected, beta=0.0)
        dpo.train_dpo(policy, reference, feats, chosen, rejected,
                      beta=0.0, epochs=25, lr=1.0)
        after = dpo.preference_metrics(policy, reference, feats,
                                       chosen, rejected, beta=0.0)
        self.assertEqual(policy.weights_hash(), reference.weights_hash())
        self.assertEqual(before["reward_margin"], 0.0)
        self.assertEqual(after["reward_margin"], 0.0)
        self.assertEqual(after["kl_label_distribution"], 0.0)

    def test_reference_is_never_written_to(self):
        feats, chosen, rejected, _s, reference, _p = _pairs()
        before = reference.weights_hash()
        policy = copy.deepcopy(reference)
        losses = dpo.train_dpo(policy, reference, feats, chosen, rejected,
                               beta=0.3, epochs=50, lr=1.0)
        self.assertEqual(reference.weights_hash(), before)
        self.assertNotEqual(policy.weights_hash(), before)
        self.assertLess(losses[-1], losses[0])

    def test_kl_of_identical_models_is_zero_and_kl_is_nonnegative(self):
        feats, _c, _r, _s, reference, _p = _pairs()
        same = dpo.preference_metrics(reference, reference, feats,
                                      _c, _r, beta=0.3)
        self.assertEqual(same["kl_label_distribution"], 0.0)
        other = M.BaseModel(seed=99)
        diff = dpo.preference_metrics(other, reference, feats, _c, _r,
                                      beta=0.3)
        self.assertGreater(diff["kl_label_distribution"], 0.0)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = pipeline.run_experiment()

    def test_param_count_exact(self):
        self.assertEqual(self.res["base_params"], 6628)
        for v in self.res["betas"].values():
            self.assertEqual(v["trainable_params"], 6628)

    def test_checks_all_true(self):
        self.assertTrue(self.res["checks"]["reference_frozen"])
        self.assertTrue(self.res["checks"]["beta0_policy_is_reference"])

    def test_reference_shows_the_planted_gap(self):
        ref = self.res["reference"]
        self.assertEqual(ref["preference_accuracy"], 0.75)
        self.assertEqual(ref["target_accuracy"], 0.75)
        self.assertEqual(ref["source_accuracy"], 1.0)

    def test_beta0_arm_is_exactly_the_reference(self):
        arm = self.res["betas"][0.0]
        for key in ("preference_accuracy", "target_accuracy",
                    "source_accuracy"):
            self.assertEqual(arm[key]["mean"], self.res["reference"][key])
        self.assertEqual(arm["reward_margin"]["mean"], 0.0)
        self.assertEqual(arm["kl_label_distribution"]["mean"], 0.0)

    def test_mid_beta_learns_the_preferences(self):
        arm = self.res["betas"][0.5]
        self.assertGreaterEqual(arm["preference_accuracy"]["mean"], 0.95)
        self.assertGreaterEqual(arm["target_accuracy"]["mean"], 0.84)
        self.assertGreater(arm["reward_margin"]["mean"], 0.0)

    def test_small_beta_drifts_more_than_large_beta(self):
        kl_small = self.res["betas"][0.1]["kl_label_distribution"]["mean"]
        kl_large = self.res["betas"][1.0]["kl_label_distribution"]["mean"]
        self.assertGreater(kl_small, kl_large)

    def test_small_beta_pays_for_drift_in_accuracy(self):
        # The kit's honest negative: at beta=0.1 the pairwise objective
        # is satisfied by moving far, and plain argmax accuracy is
        # WORSE than at beta=0.5 despite a healthy preference accuracy.
        self.assertLess(self.res["betas"][0.1]["target_accuracy"]["mean"],
                        self.res["betas"][0.5]["target_accuracy"]["mean"])


class TestGeneratorAndMetrics(unittest.TestCase):
    def test_shift_labels_flip(self):
        src = {t["text"].split()[-2] + " " + t["text"].split()[-1]: t["intent"]
               for t in generator.generate("source", 1, 0, 300)}
        tgt = {t["text"].split()[-2] + " " + t["text"].split()[-1]: t["intent"]
               for t in generator.generate("target", 1, 0, 300)}
        for phrase, (s_int, t_int) in generator.SHIFT_PHRASES.items():
            self.assertEqual(src[phrase], s_int)
            self.assertEqual(tgt[phrase], t_int)

    def test_metrics_sanity(self):
        y = np.array([0, 1, 2, 3])
        self.assertEqual(metrics.accuracy(y, y), 1.0)
        self.assertEqual(metrics.accuracy(y, np.array([0, 0, 0, 0])), 0.25)


if __name__ == "__main__":
    unittest.main()
