"""Versioned selection-v3 scoring and explicit teacher-forced alignment."""
import re

import torch

from .answer_protocol import judge, normalize

LETTERS = "ABCD"


def free_score(expected, response, status, entity):
    row = judge(expected, response, status, entity=entity)
    row["protocol"] = "selection-v3"
    if status == "complete" and row["passed"] is None and entity:
        subject = re.escape(normalize(entity))
        text = normalize(response).rstrip(".!?")
        if re.fullmatch(
            rf"(?:there is no (?:entry|record|information) for {subject}|"
            rf"i (?:cannot|can't) determine the color of {subject}|"
            rf"the color of {subject} is unknown because (?:it is not recorded|no record is provided))",
            text,
        ):
            row.update(answer="unknown", passed=row["expected"] == "unknown", status="classified")
    return row


def tokenize_candidates(tokenizer, rendered):
    context = tokenizer.encode(rendered, add_special_tokens=False)
    suffixes = []
    for letter in LETTERS:
        complete = tokenizer.encode(rendered + letter, add_special_tokens=False)
        if complete[:len(context)] != context or len(complete) <= len(context):
            raise ValueError("unstable prompt/candidate token boundary")
        suffixes.append(complete[len(context):])
    if len({tuple(suffix) for suffix in suffixes}) != len(suffixes):
        raise ValueError("candidates are not distinct")
    return context, suffixes


@torch.inference_mode()
def candidate_logprobs(model, context, suffixes):
    """Sum conditional candidate-token log probabilities, excluding prompt and EOS."""
    if not context or not suffixes or any(not suffix for suffix in suffixes):
        raise ValueError("context and candidates must be nonempty")

    def tail(tokens, count):
        ids = torch.tensor([tokens])
        result = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       use_cache=False, logits_to_keep=count)
        return result.logits[0, -count:].float().log_softmax(-1)

    if all(len(suffix) == 1 for suffix in suffixes):
        return tail(context, 1)[0, [suffix[0] for suffix in suffixes]].tolist()
    return [tail(context + suffix[:-1], len(suffix)).gather(
        1, torch.tensor(suffix)[:, None]).sum().item() for suffix in suffixes]
