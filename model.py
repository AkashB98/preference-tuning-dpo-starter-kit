"""The tiny classifier — vendored from the sibling kit `lora-finetune-eval-kit`.

Same model family, same code paths (hashed bag-of-words features, frozen
random projection, one hidden layer, 4 intent classes, 6,628 parameters),
so the two kits' numbers are about the *training method*, not about a
different model. The LoRA adapter code from the sibling kit is omitted:
here the policy is the full model, fine-tuned directly by the DPO loss
(see dpo.py), and the frozen reference is a second, untouched instance
of this same class.

Architecture (fixed):
  tokens -> hashed bag-of-words (256 dims, FROZEN)
         -> frozen random projection (256 -> 64, tanh)
         -> hidden layer  W1 (64 -> 96, ReLU)
         -> output layer  W2 (96 -> 4)

Gradients are hand-derived (no autograd): softmax cross-entropy at the
output for pretraining, and the DPO gradient in dpo.py for preference
training. Both are verified against finite differences in the tests.
"""
import hashlib

import numpy as np

VOCAB_HASH_DIM = 256
PROJ_DIM = 64
HIDDEN_DIM = 96
N_CLASSES = 4


def featurize(texts, proj):
    """Hashed bag-of-words -> frozen projection -> tanh features."""
    x = np.zeros((len(texts), VOCAB_HASH_DIM))
    for i, text in enumerate(texts):
        for tok in text.lower().split():
            # Stable hash (md5), NOT builtin hash(): that is randomised
            # per process and would make every run see different features.
            digest = hashlib.md5(tok.encode()).digest()
            x[i, int.from_bytes(digest[:4], "little") % VOCAB_HASH_DIM] += 1.0
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-9)
    return np.tanh(x @ proj)


def make_projection(seed=7):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0 / np.sqrt(VOCAB_HASH_DIM), (VOCAB_HASH_DIM, PROJ_DIM))


class BaseModel:
    def __init__(self, seed=11):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1.0 / np.sqrt(PROJ_DIM), (PROJ_DIM, HIDDEN_DIM))
        self.b1 = np.zeros(HIDDEN_DIM)
        self.W2 = rng.normal(0, 1.0 / np.sqrt(HIDDEN_DIM), (HIDDEN_DIM, N_CLASSES))
        self.b2 = np.zeros(N_CLASSES)

    def weights_hash(self):
        h = hashlib.sha256()
        for w in (self.W1, self.b1, self.W2, self.b2):
            h.update(np.ascontiguousarray(w).tobytes())
        return h.hexdigest()

    def param_count(self):
        return int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)


def forward(base, feats, adapter=None):
    """Returns (logits, cache). This kit never uses adapters; the
    parameter is kept so call sites read identically to the sibling kit."""
    z1 = feats @ base.W1 + base.b1
    h = np.maximum(z1, 0.0)
    logits = h @ base.W2 + base.b2
    cache = (feats, z1, h)
    return logits, cache


def predict(base, feats, adapter=None):
    logits, _ = forward(base, feats, adapter)
    return np.argmax(logits, axis=1)


def log_softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def log_probs(model, feats):
    logits, _ = forward(model, feats, None)
    return log_softmax(logits)


def _softmax_ce(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = len(y)
    loss = -np.log(np.maximum(probs[np.arange(n), y], 1e-12)).mean()
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    return loss, dlogits


def full_loss_and_grads(model, feats, y):
    """Cross-entropy loss and analytic gradients wrt (W1, b1, W2, b2)."""
    logits, (x, z1, h) = forward(model, feats, None)
    loss, dlogits = _softmax_ce(logits, y)
    dh = dlogits @ model.W2.T
    dW2 = h.T @ dlogits
    db2 = dlogits.sum(axis=0)
    dz1 = dh * (z1 > 0)
    dW1 = x.T @ dz1
    db1 = dz1.sum(axis=0)
    return loss, (dW1, db1, dW2, db2)


def train_full(model, feats, y, epochs=300, lr=0.5):
    """Full fine-tune by cross-entropy: every weight is trainable.
    Mutates `model` in place — callers pass a dedicated instance."""
    losses = []
    for _ in range(epochs):
        loss, (dW1, db1, dW2, db2) = full_loss_and_grads(model, feats, y)
        losses.append(loss)
        model.W1 -= lr * dW1
        model.b1 -= lr * db1
        model.W2 -= lr * dW2
        model.b2 -= lr * db2
    return losses


def train_base(model, feats, y, epochs=300, lr=0.5):
    """'Pretraining': full training on the source distribution. The
    resulting model becomes BOTH the frozen DPO reference and the
    initial policy (a deep copy — see pipeline.py)."""
    return train_full(model, feats, y, epochs=epochs, lr=lr)
