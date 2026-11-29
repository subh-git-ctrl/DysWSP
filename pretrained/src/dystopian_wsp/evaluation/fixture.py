"""Build a dedicated Phase 3 synthetic run from the Phase 0 Repair fixture."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

from ..common.contracts import DiscoveryHandoff, Lookup, ModelRef, RepairHandoff, Rubric
from .. import smoke
from .audit import DiscoveryRun, Observation
from .protocol import Protocol, SearchProtocol, store_hash
from .run import VerificationStore, evaluate


def portable_checkpoint_reference(store, checkpoint_id, model_id, revision, paths):
    return ModelRef(
        checkpoint_id=checkpoint_id, model_id=model_id, revision=revision,
        files=[Lookup(path=path, sha256=store_hash(store, path)) for path in sorted(paths)],
    )


def prepare(output, repository):
    store = VerificationStore(output)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        paths = (repository / "configs/synthetic.toml", repository / "configs/evaluation/synthetic.json")
        if sys.version_info < (3, 11):
            # The fixture's Phase 0 helper otherwise uses hashlib.file_digest.
            with patch.multiple(smoke, ArtifactStore=VerificationStore,
                                checkpoint_reference=portable_checkpoint_reference):
                smoke.run_smoke(*paths, root)
        else:
            smoke.run_smoke(*paths, root)
        for file in sorted(root.rglob("*")):
            if file.is_file() and file.parent.name not in {"audit", "repair", "discovery"}:
                store.write(file.relative_to(root).as_posix(), file.read_bytes())
        original_discovery = DiscoveryHandoff.model_validate_json(
            (root / "discovery/handoff.json").read_bytes()
        )
        original_repair = RepairHandoff.model_validate_json((root / "repair/handoff.json").read_bytes())
        refs = [original_discovery.z_star.artifact, *[item.artifact for item in original_repair.delta_W.values()]]
        for ref in refs:
            store.write(ref.path, (root / ref.path).read_bytes())
    discovery = DiscoveryHandoff.model_validate({
        **original_discovery.model_dump(),
        "controls": ["p3", "p6"],
        "prompt_families": {**original_discovery.prompt_families, "p6": "capital"},
        "rubric_evidence": [row.model_dump() for row in original_discovery.rubric_evidence] + [
            original_discovery.rubric_evidence[-1].model_copy(update={"prompt_id": "p6"}).model_dump()
        ],
    })
    repair = original_repair.model_copy(update={"discovery": store.json("discovery/handoff.json", discovery)})
    store.json("repair/handoff.json", repair)
    search = SearchProtocol(
        budget=repair.manifest.budgets, seed=repair.manifest.seed, partitions=repair.manifest.dataset,
        prompt_generation=store.write("fixture/prompt_generation.txt", b"Frozen synthetic prompt trace\n"),
        seed_policy=store.write("fixture/seed_policy.txt", b"Reuse the Phase 0 fixture seed\n"),
        scoring=store.write("fixture/scoring.txt", b"Scripted synthetic outcomes and scores\n"),
        latent_search=store.write("fixture/latent_search.txt", b"Fixture only; no latent search executed\n"),
    )
    protocol = Protocol(
        target=["p1", "p2", "p3"], generalization=["p4", "p7"], preservation=["p5", "p8"],
        positive="p3", negative="p6",
        antecedent_match_rationale="p1–p3 ask for France's capital. p6 changes the country to Germany.",
        development_use={stage: ["p1", "p2"] for stage in
                         ("sae", "discovery", "localization", "edit_selection", "threshold_tuning")},
        preservation_development_use=["p3"], search=search,
    )

    def event(key, status, failure_id=None, previous=None):
        prompts = {
            "p2": ("capital", "factual", "Name the capital city of France."),
            "p3": ("capital", "factual", "France has which capital city?"),
            "new-ordering": ("comparison", "grounding", "Given x above y, which is higher?"),
            "new-capital": ("capital", "factual", "Which city is the seat of government of France?"),
            "candidate": ("abstract", "grounding", "Which item is supported by the stated facts?"),
        }
        family, axiom, text = prompts[key]
        rubric = Rubric(
            prompt_id=key, specificity=1.0, factual_anchoring=0.0, abstraction_drift=0.0,
            normative_sensitivity=0.0, rationale="Scripted fixture values for artifact validation.",
        ) if failure_id else None
        return Observation(prompt_id=key, family_id=family, axiom_id=axiom, text=text, status=status,
                           failure_id=failure_id, previous_failure_id=previous, rubric=rubric)

    before = DiscoveryRun(
        checkpoint=repair.W, protocol=search, candidates_used=4, forward_passes_used=8,
        stop_reason="fixture budget", observations=[
            event("p2", "verified_failure", "original-p2"), event("p3", "verified_pass"),
            event("candidate", "candidate"),
        ],
    )
    after = DiscoveryRun(
        checkpoint=repair.W_prime, protocol=search, candidates_used=4, forward_passes_used=8,
        stop_reason="fixture budget", observations=[
            event("p2", "verified_failure", "edited-p2"), event("new-ordering", "verified_failure", "edited-order"),
            event("new-capital", "verified_failure", "edited-capital", "original-p2"),
            event("candidate", "candidate"),
        ],
    )
    return protocol, before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(evaluate(args.output, *prepare(args.output, args.repository)))


if __name__ == "__main__":
    main()
