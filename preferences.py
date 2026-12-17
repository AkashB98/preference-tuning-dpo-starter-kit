"""Preference-pair construction over classifier outputs.

This kit's "policy" is a classifier's label distribution, and a
preference pair is a (prompt, chosen label, rejected label) triple over
that distribution — a toy setup for learning the DPO loss mechanics,
not preference data over generated text.

Pair rule (deterministic, disclosed):
- chosen   = the correct TARGET-desk label for the ticket.
- rejected = on tickets built from a shift phrase, the SOURCE-desk
             label for that phrase (the label the pretrained reference
             was taught, and the exact behaviour preference training is
             supposed to un-teach);
             on every other ticket, the reference model's most likely
             WRONG label (its highest-log-probability label other than
             the chosen one) — the most plausible mistake to push down.

Pairs are built from TARGET-desk tickets only. Train pairs come from
the target-train split, held-out pairs from the target-test split; the
generator's seeds keep the two disjoint.
"""
import numpy as np

import generator
import model as M


def is_shift_ticket(text):
    return any(phrase in text for phrase in generator.SHIFT_PHRASES)


def build_pairs(tickets, reference, proj):
    """Returns (feats, chosen, rejected, is_shift) for a ticket list.

    `reference` is the frozen pretrained model: it supplies the
    plausible-wrong rejected labels for non-shift tickets.
    """
    feats = M.featurize([t["text"] for t in tickets], proj)
    chosen = np.array([generator.INTENT_ID[t["intent"]] for t in tickets])
    ref_logp = M.log_probs(reference, feats)
    rejected = np.empty_like(chosen)
    shift = np.zeros(len(tickets), dtype=bool)
    for i, t in enumerate(tickets):
        src_label = None
        for phrase, (src_intent, _tgt_intent) in generator.SHIFT_PHRASES.items():
            if phrase in t["text"]:
                src_label = generator.INTENT_ID[src_intent]
                break
        if src_label is not None:
            rejected[i] = src_label
            shift[i] = True
        else:
            masked = ref_logp[i].copy()
            masked[chosen[i]] = -np.inf
            rejected[i] = int(np.argmax(masked))
    return feats, chosen, rejected, shift
