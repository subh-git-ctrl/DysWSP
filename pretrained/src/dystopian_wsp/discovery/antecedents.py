"""Bounded recovery using frozen, meaning-preserving alternate wordings."""
import torch
from torch.nn import functional as F

from .backend import response_record
from .scoring import scorer_for


def recover(model, backend, config, settings, meter, source_row, candidates, target, layer, generations_left):
    rows = []
    recovered = None
    with torch.no_grad():
        decoded = model.decoder(target)
        for prompt in candidates:
            if generations_left <= 0:
                rows.append({"prompt_id": prompt.prompt_id, "reason": "generation_budget"})
                break
            if not meter.admit(forwards=settings.max_new_tokens + 1):
                rows.append({"prompt_id": prompt.prompt_id, "reason": "search_budget"})
                break
            generation = backend.generate(prompt, config, settings.max_new_tokens)
            meter.forward(generation.generated_tokens)
            generations_left -= 1
            evidence = response_record(prompt, generation, scorer_for(settings))
            row = {"prompt_id": prompt.prompt_id, "evidence": evidence, "accepted": False}
            rows.append(row)
            if (evidence["passed"] is not False or evidence["category"] != source_row["category"]
                    or evidence["answer"] != source_row["answer"]):
                row["reason"] = "behavior_not_equivalent"
                continue
            activation, = backend.extract([prompt], config.model_copy(update={"layers": [layer]}))
            meter.forward(1)
            position = len(activation.values) - 1 - settings.token_from_end
            if position < 0:
                row["reason"] = "token_unavailable"
                continue
            values = activation.values[position].float()
            latent = model.encode(values)
            cosine = F.cosine_similarity(target, latent, dim=0).item()
            distance = (decoded - values).norm().item()
            error = (model.decoder(latent) - values).norm().item()
            row.update(cosine=cosine, reconstruction_distance=distance, reconstruction_error=error, token=position)
            if cosine < settings.min_cosine or distance > settings.max_recovery_distance or error > settings.max_reconstruction_error:
                row["reason"] = "representation_threshold"
                continue
            row["accepted"] = True
            row["reason"] = "equivalent_failure"
            recovered = {**row, "activation": values}
            break
    return recovered, rows
