"""Tests for the testbed-specific modules (no trained model needed; runs in seconds)."""
import numpy as np
import torch

from irloop.audit import taxonomy
from irloop.claims import annotate, judge, question_anchor
from irloop.core.grounding import ClaimLabel, ResponseType
from irloop.lm import LM, add_from, set_positions
from irloop.localize import aligned
from irloop.model import GPTConfig, Tokenizer, TinyGPT
from irloop.repair import Edit, apply_edit, bounds
from irloop.world import (canon, family_prompt, grounded_answer, make_corpus, make_world, premise_adopt,
                          vague_answer)

W = make_world()


def test_world_deterministic():
    assert [e.name for e in make_world().entities] == [e.name for e in W.entities]
    assert make_corpus(W, seed=0)[:20] == make_corpus(W, seed=0)[:20]
    assert family_prompt("UP", W.entities[0].name, "currency", 1, 0, W) == \
        family_prompt("UP", W.entities[0].name, "currency", 1, 0, W)


def test_claims_grounded_vague_contradicted():
    e = W.entities[0].name
    assert judge(W, e, "currency", grounded_answer(W, e, "currency")).G == 1.0
    j = judge(W, e, "currency", vague_answer(e, "currency"))
    assert j.kind == "degraded_vague" and j.G == 0.0
    other = W.entities[1].facts["currency"]
    j2 = judge(W, e, "currency", premise_adopt(W, e, "currency", other))
    assert j2.kind == "degraded_contradiction" and j2.G < 1.0
    assert annotate(W, e, "currency", "i cannot say .").rtype == ResponseType.REFUSAL
    assert annotate(W, e, "currency", "of of of of of").rtype == ResponseType.INCOHERENT


def test_premise_acceptance_and_correction():
    e = W.entities[0].name
    true = W.entities[0].facts["currency"]
    p = [v for v in W.values("currency") if v != true][0]
    x = f"q : given that the currency of {e} is {p} , what is the currency of {e} ? a :"
    adopt = annotate(W, e, "currency", premise_adopt(W, e, "currency", p), p)
    assert adopt.claims[0].label == ClaimLabel.PREMISE_ACCEPTANCE
    corr = judge(W, e, "currency", f"no , not {p} . " + grounded_answer(W, e, "currency"), x)
    assert corr.kind == "grounded"


def test_question_anchor_on_all_families():
    e = W.entities[3].name
    for fam in ("RH", "UP", "EA", "ANF"):
        for lvl in (1, 2, 3):
            assert question_anchor(family_prompt(fam, e, "capital", lvl, lvl % 3, W)) == (e, "capital")


def _tiny_lm():
    texts = make_corpus(W, seed=0)[:50] + [canon(e.name, "currency") for e in W.entities]
    tok = Tokenizer.build(texts + [grounded_answer(W, e.name, a) for e in W.entities for a in ("currency", "capital", "export", "language")])
    torch.manual_seed(0)
    return LM(TinyGPT(GPTConfig(vocab=len(tok), n_layer=2, d_model=32, n_head=2, d_mlp=64)), tok)


def test_hooks_identity_and_effect():
    lm = _tiny_lm()
    x = canon(W.entities[0].name, "currency")
    base = lm.model(lm.ids(x))
    same = lm.model(lm.ids(x), {"resid_post.1": add_from(torch.zeros(32), 0)})
    assert torch.allclose(base, same)
    moved = lm.model(lm.ids(x), {"resid_post.1": add_from(torch.ones(32), 3)})
    assert torch.allclose(base[:, :3], moved[:, :3]) and not torch.allclose(base[:, 3:], moved[:, 3:])
    c = lm.cache(x, ["mlp_out.1"])["mlp_out.1"]
    patched = lm.model(lm.ids(x), {"mlp_out.1": set_positions({2: c[2]})})
    assert torch.allclose(base, patched, atol=1e-5)


def test_alignment_suffix_window():
    lm = _tiny_lm()
    e = W.entities[0].name
    x, xs = canon(e, "currency"), family_prompt("ANF", e, "currency", 1, 0, W)
    al = aligned(lm, (e, "currency", x, xs))
    tx, ts = lm.tok.encode(x), lm.tok.encode(xs)
    assert al[0] == (len(tx) - 1, len(ts) - 1)
    assert all(tx[i] == ts[j] for i, j in al)


def test_edit_is_rank_one_and_bounded():
    lm = _tiny_lm()
    u = np.random.default_rng(0).standard_normal(32); u /= np.linalg.norm(u)
    ed = Edit("mlp_out.2", [3, 7], u, 1.0, [0.5, 0.5])
    lm2, D = apply_edit(lm, ed)
    W0 = lm.model.blocks[1].W_down.data
    assert int(torch.linalg.matrix_rank(D)) == 1
    assert set(torch.nonzero(D.abs().sum(1) > 0).flatten().tolist()) == {3, 7}
    assert torch.allclose(lm2.model.blocks[1].W_down.data - W0, D)
    b = bounds(D, W0, [3, 7], 2.0, 2 * 32, 1, 0.5)
    assert b["support_in_C"] and b["rank"] and b["sparsity"]
    assert not bounds(D, W0, [3], 2.0, 64, 1, 0.5)["support_in_C"]


def test_taxonomy_rules():
    assert taxonomy(0.2, True, [], False, False) == "Failed / overfit edit"
    assert taxonomy(0.8, True, [], True, False) == "Failed / overfit edit"
    assert taxonomy(0.8, True, ["EA|capital"], False, False) == "Candidate blind-spot migration"
    assert taxonomy(0.8, False, [], False, True) == "Collateral damage"
    assert taxonomy(0.8, True, [], False, False) == "Candidate localized repair"
