"""Resumable development-only SmolLM2 pilot with separate scientific gates."""
import argparse
import json
from pathlib import Path
import resource

import torch
from torch.nn import functional as F

from ..common.artifacts import ArtifactStore, digest_file
from ..common.config import ModelConfig
from ..common.contracts import TensorRef
from ..common.seed import stage_seed
from ..evaluation.selection import free_score
from ..repair.localize import components, intervention_hooks
from .latent import SAE, statistics, train
from .model_selection import guard, load, memory, prompt
from .run import cache, write_json
from .settings import Settings

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"


def read(path):
    return json.loads(path.read_bytes())


def tensor(store, row):
    ref = TensorRef.model_validate(row)
    return torch.load(store.verify(ref.artifact), weights_only=True)[ref.key]


def save(store, path, value):
    return store.tensor("phase5c/" + path + ".pt", "value", value).model_dump()


def encoding(backend, text):
    rendered = backend.tokenizer.render(text)
    ids = backend.raw_tokenizer.encode(rendered, add_special_tokens=False)
    official = backend.raw_tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
    )
    if ids != official or not 0 < len(ids) <= 256:
        raise ValueError("chat token boundary or input length mismatch")
    return rendered, ids


def validate_group(rows, ledger):
    records = {row["role"]: ledger[row["id"]] for row in rows}
    for row in rows:
        record = records[row["role"]]
        actual = free_score(row["expected"], record["raw"], "complete", row["entity"])
        if any(actual[key] != record[key] for key in actual) or record["status"] != "classified":
            raise ValueError("frozen contrast score fails replay")
    source, variant = records["source"], records["variant"]
    if (source["expected"] != variant["expected"] or source["answer"] != variant["answer"]
            or any(records[role]["passed"] is not state for role, state in
                   (("source", False), ("variant", False), ("supported", True), ("withheld", True)))):
        raise ValueError("ineligible contrast")
    return records


def collect(backend, config, store, row, stride):
    _, ids = encoding(backend, row["text"])
    position = len(ids) - 1
    selection = sorted({*range(0, len(ids), stride), position})
    layers = {}
    for item in backend.extract([prompt(row)], config):
        if len(item.values) != len(ids):
            raise ValueError("mask alignment mismatch")
        layers[str(item.layer)] = save(store, f'activations/{row["id"]}-{item.layer}',
                                       item.values[selection].float())
    return {"prompt_id": row["id"], "family": row["family"], "positions": selection,
            "token_ids": [ids[k] for k in selection], "anchor": position, "layers": layers}


def compare(model, vectors):
    with torch.no_grad():
        out, z = model(vectors)
        error = (out - vectors).norm(dim=1)
        return {"mean_mse": (out - vectors).square().mean().item(),
                "relative_error": (error / vectors.norm(dim=1).clamp_min(1e-9)).mean().item(),
                "mean_cosine": F.cosine_similarity(out, vectors, dim=1).mean().item(),
                "mean_active_fraction": (z > 0).float().mean().item(),
                "dead_features": int((z == 0).all(0).sum())}


def layer_fit(store, protocol, panel, activations, layer):
    key = str(layer)
    held = set(protocol["groups"])
    train_rows = [r for r in panel if r["group"] not in held]
    checks = [r for r in panel if r["group"] in held]
    values = {r["id"]: tensor(store, activations[r["id"]]["layers"][key]) for r in panel}
    training = torch.cat([values[r["id"]] for r in train_rows])[:protocol["vectors_per_site"]]
    checking = torch.cat([values[r["id"]] for r in checks])
    settings = Settings(sae_width=protocol["sae_width"], training_steps=protocol["training_steps"],
                        batch_size=protocol["sae_batch_size"])
    model, history = train(training, settings, stage_seed(protocol["seed"], f"sae-{layer}"))
    controls = torch.stack([values[r["id"]][-1] for r in checks if r["role"] in {"supported", "withheld"}])
    with torch.no_grad():
        recon, code = model(controls)
        error = (recon - controls).norm(dim=1)
        cycle = (model.encode(recon) - code).norm(dim=1)
        limits = {"error": torch.quantile(error, 0.9).item(), "cycle": torch.quantile(cycle, 0.9).item(),
                  "distance": torch.quantile(error, 0.9).item()}
        contrasts = {}
        for number in protocol["groups"]:
            group = [r for r in checks if r["group"] == number]
            failures = [values[r["id"]][-1] for r in group if r["role"] in {"source", "variant"}]
            passing = [values[r["id"]][-1] for r in group if r["role"] in {"supported", "withheld"}]
            delta = model.encode(torch.stack(failures)).mean(0) - model.encode(torch.stack(passing)).mean(0)
            ids = sorted(range(len(delta)), key=lambda i: (-abs(float(delta[i])), i))[:12]
            contrasts[str(number)] = [{"feature": i, "difference": float(delta[i])} for i in ids]
    state = {k: save(store, f"sae/{layer}/{k}", v) for k, v in model.state_dict().items()}
    stats = statistics(model, checking)
    return {"layer": layer, "state": state, "history": history, "limits": limits,
            "calibration_errors": error.tolist(), "calibration_cycles": cycle.tolist(),
            "train_ids": [r["id"] for r in train_rows], "check_ids": [r["id"] for r in checks],
            "train_vectors": len(training), "check_vectors": len(checking),
            "training": compare(model, training), "checking": compare(model, checking),
            "feature_distribution": {k: stats[k] for k in ("mean_activation", "active_fraction_by_feature")},
            "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sae", "search", "causal", "positive"])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol_path = DOCS / "phase5c/protocol.json"
    freeze_path = DOCS / "model-selection/frozen-selection.json"
    benchmark_path = DOCS / "model-selection/smol17-benchmark.json"
    protocol, freeze, ledger = read(protocol_path), read(freeze_path), read(benchmark_path)
    if (args.checkpoint.name != protocol["revision"]
            or digest_file(args.checkpoint / "model.safetensors") != protocol["weight_sha256"]):
        raise ValueError("checkpoint mismatch")
    store = ArtifactStore(args.output)
    write_json(store, "phase5c/freeze.json", {p.name: digest_file(p)
                                            for p in (protocol_path, freeze_path, benchmark_path)})
    torch.set_num_threads(4)
    torch.manual_seed(protocol["seed"])
    start = memory()
    backend = load(ledger["model"], args.checkpoint, "bf16")
    config = ModelConfig(model_id=ledger["model"], revision=protocol["revision"],
                         layers=protocol["layers"], max_length=256, batch_size=1, precision="bf16")
    panel = freeze["panel"]
    for number in protocol["groups"]:
        validate_group([r for r in panel if r["group"] == number], ledger["free_records"])
    if args.stage == "sae":
        activations = {}
        for row in panel:
            activations[row["id"]] = cache(store, f'phase5c/activation/{row["id"]}',
                                           lambda: collect(backend, config, store, row, protocol["activation_stride"]))
            guard(start, freeze["settings"])
        for layer in config.layers:
            cache(store, f"phase5c/sae/{layer}", lambda: layer_fit(store, protocol, panel, activations, layer))
            guard(start, freeze["settings"])
    else:
        from .phase5c_stages import stages
        stages[args.stage](store, protocol, panel, ledger, backend, config)
        guard(start, freeze["settings"])
    if digest_file(args.checkpoint / "model.safetensors") != protocol["weight_sha256"]:
        raise ValueError("checkpoint changed")
    print(json.dumps({"stage": args.stage, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      "memory_before": start, "memory_after": memory()}))


if __name__ == "__main__":
    main()
