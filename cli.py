"""CLI: run the DPO beta-sweep experiment and its integrity checks.

Usage:
  python3 cli.py run            # full 3-seed experiment, prints the table
  python3 cli.py check          # integrity checks only (exit 0 = all pass)
"""
import json
import sys

import pipeline


def _fmt(cell):
    return f"{cell['mean']:.4f} ± {cell['std']:.4f}"


def cmd_run():
    r = pipeline.run_experiment()
    ref = r["reference"]
    print(f"Base model parameters: {r['base_params']}   seeds: {r['n_seeds']}")
    print(f"Splits/pairs: {json.dumps(r['sizes'])}")
    print(f"Reference (frozen): preference acc {ref['preference_accuracy']:.4f}, "
          f"target acc {ref['target_accuracy']:.4f}, "
          f"source acc {ref['source_accuracy']:.4f}")
    print()
    hdr = (f"{'beta':>6}  {'pref acc':>16}  {'reward margin':>16}  "
           f"{'KL (labels)':>16}  {'target acc':>16}  {'source acc':>16}")
    print(hdr)
    for beta, v in r["betas"].items():
        print(f"{beta:>6.2f}  {_fmt(v['preference_accuracy']):>16}  "
              f"{_fmt(v['reward_margin']):>16}  "
              f"{_fmt(v['kl_label_distribution']):>16}  "
              f"{_fmt(v['target_accuracy']):>16}  "
              f"{_fmt(v['source_accuracy']):>16}")
    print()
    print("Checks:", json.dumps(r["checks"]))
    return r


def cmd_check():
    r = pipeline.run_experiment(seeds=(1,))
    ok = all(r["checks"].values())
    print(json.dumps(r["checks"], indent=1))
    print("ALL CHECKS PASS" if ok else "CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        cmd_run()
    elif cmd == "check":
        sys.exit(cmd_check())
    else:
        print(__doc__)
        sys.exit(2)
