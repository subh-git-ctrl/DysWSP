"""E01 - Train the testbed model M_W and check it knows the facts (canonical accuracy).

Output: results/models/testbed.pt, results/e01_train.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from irloop.claims import judge                       # noqa: E402
from irloop.config import get_config                  # noqa: E402
from irloop.lm import LM                              # noqa: E402
from irloop.model import TinyGPT                      # noqa: E402
from irloop.train import train_testbed                # noqa: E402
from irloop.world import ATTRS, canon, make_world     # noqa: E402


def main():
    cfg = get_config()
    os.makedirs(os.path.join(cfg.results, "models"), exist_ok=True)
    path = os.path.join(cfg.results, "models", "testbed.pt")
    print(f"[E01] training testbed ({cfg.train_steps} steps)")
    meta = train_testbed(path, cfg.world_seed, cfg.train_seed, cfg.train_steps)
    model, tok, _ = TinyGPT.load(path)
    lm, w = LM(model, tok), make_world(seed=cfg.world_seed)
    ok, n, by_split = 0, 0, {"frame_seen": [0, 0], "frame_unseen": [0, 0]}
    for ent in w.entities:
        for a in ATTRS:
            for k in range(3):
                j = judge(w, ent.name, a, lm.generate(canon(ent.name, a, k))[0])
                g = int(j.kind == "grounded")
                ok += g; n += 1
                s = by_split["frame_seen" if ent.frame_seen else "frame_unseen"]
                s[0] += g; s[1] += 1
    refusals = sum(lm.generate(canon(u, "currency"))[0].startswith("i cannot") for u in w.unknown)
    res = {"meta": meta, "canonical_accuracy": ok / n, "n_canonical": n,
           "canonical_accuracy_by_split": {k: v[0] / v[1] for k, v in by_split.items()},
           "unknown_entity_refusal_rate": refusals / len(w.unknown),
           "heldout_statement_nll": lm.nll([f"the {a} of {e.name} is {e.facts[a]} ." for e in w.entities for a in ATTRS])}
    json.dump(res, open(os.path.join(cfg.results, "e01_train.json"), "w"), indent=1)
    print(f"[E01] canonical accuracy {res['canonical_accuracy']:.3f} over {n}; "
          f"refusal on unknown names {res['unknown_entity_refusal_rate']:.2f}")


if __name__ == "__main__":
    main()
