"""Direct Preference Optimization (Rafailov et al., 2023,
arXiv:2305.18290) — the loss and its hand-written gradients, in numpy.

The "policy" here is a tiny classifier and pi(y | x) is its softmax
probability for label y. For a preference pair (x, y_w chosen,
y_l rejected) and a FROZEN reference model pi_ref, DPO minimises

    L = - E[ log sigmoid( beta * ( log pi(y_w|x) - log pi_ref(y_w|x)
                                 - log pi(y_l|x) + log pi_ref(y_l|x) ) ) ]

The quantity beta * log( pi(y|x) / pi_ref(y|x) ) is the *implicit
reward* DPO assigns to label y; the loss pushes the chosen label's
implicit reward above the rejected label's. beta controls how far the
policy may drift from the reference: small beta demands a large
log-ratio to satisfy the loss (weak drift control), large beta is
satisfied by a small log-ratio (strong drift control).

Gradient (per pair, writing u for the sigmoid's argument and
s = sigmoid(u)):  dL/du = s - 1, and because the reference terms are
constant and d/dlogits [log pi(y_w) - log pi(y_l)] = e_w - e_l (the
softmax normaliser cancels), the gradient wrt the policy logits is

    dL/dlogits = beta * (s - 1) * (e_w - e_l) / n

from which ordinary MLP backprop gives dW1, db1, dW2, db2. The tests
verify these gradients against central finite differences, and verify
the wiring sanity check the maths predicts: at beta = 0 the gradient
is identically zero, the loss is exactly log(2) per pair, and the
policy cannot move — the reward margin stays flat.
"""
import numpy as np

import model as M


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def dpo_loss_and_grads(policy, ref_logp, feats, chosen, rejected, beta):
    """DPO loss and analytic gradients wrt (W1, b1, W2, b2) of `policy`.

    `ref_logp` is the frozen reference's log-softmax on the same feats,
    precomputed by the caller (the reference never moves, so its
    log-probs are a constant of the training run).
    """
    logits, (x, z1, h) = M.forward(policy, feats, None)
    lp = M.log_softmax(logits)
    n = len(chosen)
    ar = np.arange(n)
    logratio_w = lp[ar, chosen] - ref_logp[ar, chosen]
    logratio_l = lp[ar, rejected] - ref_logp[ar, rejected]
    u = beta * (logratio_w - logratio_l)
    # -log sigmoid(u), stably.
    loss = float(np.logaddexp(0.0, -u).mean())
    coeff = beta * (_sigmoid(u) - 1.0) / n
    dlogits = np.zeros_like(logits)
    dlogits[ar, chosen] += coeff
    dlogits[ar, rejected] -= coeff
    dh = dlogits @ policy.W2.T
    dW2 = h.T @ dlogits
    db2 = dlogits.sum(axis=0)
    dz1 = dh * (z1 > 0)
    dW1 = x.T @ dz1
    db1 = dz1.sum(axis=0)
    return loss, (dW1, db1, dW2, db2)


def dpo_loss(policy, ref_logp, feats, chosen, rejected, beta):
    logits, _ = M.forward(policy, feats, None)
    lp = M.log_softmax(logits)
    ar = np.arange(len(chosen))
    u = beta * ((lp[ar, chosen] - ref_logp[ar, chosen])
                - (lp[ar, rejected] - ref_logp[ar, rejected]))
    return float(np.logaddexp(0.0, -u).mean())


def train_dpo(policy, reference, feats, chosen, rejected, beta,
              epochs=600, lr=1.0):
    """Full-batch gradient descent on ALL policy weights under the DPO
    loss. `reference` is read once (for its log-probs) and never
    written to; `policy` is mutated in place."""
    ref_logp = M.log_probs(reference, feats)
    losses = []
    for _ in range(epochs):
        loss, (dW1, db1, dW2, db2) = dpo_loss_and_grads(
            policy, ref_logp, feats, chosen, rejected, beta)
        losses.append(loss)
        policy.W1 -= lr * dW1
        policy.b1 -= lr * db1
        policy.W2 -= lr * dW2
        policy.b2 -= lr * db2
    return losses


def preference_metrics(policy, reference, feats, chosen, rejected, beta):
    """Held-out pair metrics for one trained policy.

    - preference_accuracy: fraction of pairs where the POLICY's own
      log-prob ranks chosen above rejected (argmax-style pairwise win;
      the reference plays no part in this number).
    - reward_margin: mean implicit-reward gap,
      beta * [(logratio of chosen) - (logratio of rejected)] — the
      quantity inside the loss's sigmoid.
    - logratio_margin: the same gap without the beta factor.
    - kl_label_distribution: mean over prompts of
      KL( policy label distribution || reference label distribution ),
      in nats. This is KL on the 4-label distribution ONLY — the toy
      analogue of DPO's KL control, not a sequence-level KL.
    """
    lp = M.log_probs(policy, feats)
    rlp = M.log_probs(reference, feats)
    ar = np.arange(len(chosen))
    logratio_gap = ((lp[ar, chosen] - rlp[ar, chosen])
                    - (lp[ar, rejected] - rlp[ar, rejected]))
    p = np.exp(lp)
    kl = float((p * (lp - rlp)).sum(axis=1).mean())
    return {
        "preference_accuracy": float((lp[ar, chosen] > lp[ar, rejected]).mean()),
        "reward_margin": float(beta * logratio_gap.mean()),
        "logratio_margin": float(logratio_gap.mean()),
        "kl_label_distribution": kl,
    }
