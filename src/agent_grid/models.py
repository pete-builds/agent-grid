"""The fixed menu of embedding models. Agents choose from this list; nothing else is loaded.

Shared by the control plane and the worker, so both sides refuse the same things.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbedModel:
    name: str
    dim: int
    # Memory a worker must have free before it may claim a job for this model.
    # Covers weights, activations at the worker's batch size, and headroom.
    mem_mb: int
    # Prefix the model card asks for on search queries (empty for passages).
    query_prefix: str = ""


MODELS: dict[str, EmbedModel] = {
    m.name: m
    for m in (
        EmbedModel(
            name="BAAI/bge-base-en-v1.5",
            dim=768,
            mem_mb=1500,
            query_prefix="Represent this sentence for searching relevant passages: ",
        ),
    )
}

DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"
