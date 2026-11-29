"""Auditable, declarative weight edits. Programs contain data, never executable code."""
from contextlib import contextmanager
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, model_validator
import torch

from ..common.contracts import ID, Record


class Scale(Record):
    operation: Literal["scale"]
    parameter: str
    component_id: ID
    intervention_id: ID
    factor: Annotated[FiniteFloat, Field(ge=0, le=2)]


class LowRank(Record):
    operation: Literal["low_rank"]
    parameter: str
    component_id: ID
    intervention_id: ID
    left: list[list[FiniteFloat]] = Field(min_length=1)
    right: list[list[FiniteFloat]] = Field(min_length=1)
    strength: FiniteFloat


Operation = Annotated[Scale | LowRank, Field(discriminator="operation")]


class EditProgram(Record):
    schema_version: Literal[1] = 1
    program_id: ID
    origin: Literal["external", "deterministic_heuristic"]
    rationale: str = Field(min_length=1)
    operations: list[Operation] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_targets(self):
        if len({operation.parameter for operation in self.operations}) != len(self.operations):
            raise ValueError("each parameter may occur once per program")
        return self


def heuristic_programs(ranking, factors, limit):
    programs = []
    for row in ranking:
        if row["status"] != "selected" or row["parameter"] is None:
            continue
        for factor in factors:
            if len(programs) == limit:
                return programs
            programs.append(EditProgram(
                program_id=f"heuristic-{len(programs) + 1}", origin="deterministic_heuristic",
                rationale="Test attenuation of the output projection at a selected intervention site.",
                operations=[Scale(
                    operation="scale", parameter=row["parameter"], factor=factor,
                    component_id=row["component_id"], intervention_id=row["intervention_ids"][0],
                )],
            ))
    return programs


def validate_targets(program, ranking, parameters, max_rank):
    sites = {row["component_id"]: row for row in ranking if row["status"] == "selected"}
    for operation in program.operations:
        site = sites.get(operation.component_id)
        if (site is None or site["parameter"] != operation.parameter
                or operation.intervention_id not in site["intervention_ids"]
                or operation.parameter not in parameters):
            raise ValueError(f"target lacks selected causal evidence: {operation.parameter}")
        weight = parameters[operation.parameter]
        if weight.device.type != "cpu" or not weight.is_floating_point() or weight.ndim != 2:
            raise ValueError(f"target must be a floating-point CPU matrix: {operation.parameter}")
        if isinstance(operation, LowRank):
            out_size, in_size = weight.shape
            rank = len(operation.right)
            if (rank > min(max_rank, out_size, in_size) or len(operation.left) != out_size
                    or any(len(row) != rank for row in operation.left)
                    or any(len(row) != in_size for row in operation.right)):
                raise ValueError(f"invalid low-rank factors for {operation.parameter}")


@contextmanager
def temporary_program(model, program):
    """Apply a validated program and always restore the touched tensors bitwise."""
    parameters = dict(model.named_parameters())
    originals = {}
    with torch.no_grad():
        try:
            for operation in program.operations:
                weight = parameters[operation.parameter]
                originals[operation.parameter] = weight.detach().clone()
                if isinstance(operation, Scale):
                    weight.mul_(operation.factor)
                else:
                    left = torch.tensor(operation.left, dtype=torch.float64)
                    right = torch.tensor(operation.right, dtype=torch.float64)
                    weight.copy_(weight.double() + operation.strength * (left @ right))
            yield originals, parameters
        finally:
            for name, original in originals.items():
                parameters[name].copy_(original)
            for name, original in originals.items():
                if not torch.equal(parameters[name].view(torch.uint8), original.view(torch.uint8)):
                    raise RuntimeError(f"rollback failed: {name}")


def matched_random_deltas(program, deltas, seed):
    """Match exact pre-cast L2 magnitude per tensor and nominal low-rank size."""
    if deltas.keys() != {operation.parameter for operation in program.operations}:
        raise ValueError("reference deltas must cover exactly the program targets")
    rng = torch.Generator().manual_seed(seed)
    result = {}
    for operation in program.operations:
        reference = deltas[operation.parameter]
        if reference.ndim != 2 or not torch.isfinite(reference).all():
            raise ValueError("expected a finite reference matrix")
        rows, columns = reference.shape
        if isinstance(operation, LowRank):
            rank = len(operation.right)
            left = torch.randn(rows, rank, generator=rng, dtype=torch.float64)
            right = torch.randn(rank, columns, generator=rng, dtype=torch.float64)
            direction = left @ right
        else:
            direction = torch.randn(rows, columns, generator=rng, dtype=torch.float64)
        result[operation.parameter] = direction * (reference.double().norm() / direction.norm())
    return result
