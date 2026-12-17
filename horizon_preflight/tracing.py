from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np


STAGE_TIMING_ALIASES = {
    "video_denoise_seconds": "video_denoise_enqueue_seconds",
    "action_denoise_seconds": "action_denoise_enqueue_seconds",
    "kv_cache_seconds": "kv_cache_enqueue_seconds",
}

TIMING_SEMANTICS = {
    "schema_version": 1,
    "stage_spans": "host_enqueue_timings_not_gpu_durations",
    "stage_span_alias_semantics": "host_enqueue_timings_not_gpu_durations",
    "stage_span_aliases": STAGE_TIMING_ALIASES,
    "authoritative_model_cost_fields": [
        "server_compute_seconds",
        "model_generation_seconds",
        "model_cache_seconds",
        "total_inference_seconds",
        "total_cache_seconds",
    ],
}


def _timing_semantics_marker() -> dict[str, object]:
    return {
        **TIMING_SEMANTICS,
        "stage_span_aliases": dict(STAGE_TIMING_ALIASES),
        "authoritative_model_cost_fields": list(
            TIMING_SEMANTICS["authoritative_model_cost_fields"]
        ),
    }


def preserve_stage_timing_aliases(
    timing_spans: Mapping[str, object],
) -> dict[str, object]:
    aliased_spans = dict(timing_spans)
    for legacy_name, enqueue_name in STAGE_TIMING_ALIASES.items():
        if enqueue_name in aliased_spans:
            aliased_spans[legacy_name] = aliased_spans[enqueue_name]
    return aliased_spans


def classify_execution_end(
    executed_actions: int,
    eligible_actions: int,
    env_steps: int,
    step_cap: int,
    env_done: bool,
) -> str:
    if env_done:
        return "environment_done"
    if env_steps >= step_cap:
        return "step_cap"
    if executed_actions >= eligible_actions:
        return "chunk_exhausted"
    return "interrupted"


def summarize_prediction_fidelity(
    predicted: Any,
    observed: Any,
    alignment_start: int = 0,
) -> dict[str, object] | None:
    predicted_array = np.asarray(predicted, dtype=np.float64)
    observed_array = np.asarray(observed, dtype=np.float64)

    if predicted_array.ndim != 5 or observed_array.ndim != 5:
        raise ValueError("predicted and observed must have five dimensions")
    if predicted_array.shape[:2] != observed_array.shape[:2]:
        raise ValueError("batch and channel dimensions must match")
    if predicted_array.shape[3:] != observed_array.shape[3:]:
        raise ValueError("height and width dimensions must match")
    if alignment_start < 0:
        raise ValueError("alignment_start must be non-negative")

    predicted_frames = predicted_array.shape[2]
    observed_frames = observed_array.shape[2]
    valid_frames = min(
        max(predicted_frames - alignment_start, 0),
        observed_frames,
    )
    if valid_frames == 0:
        return None

    aligned_predicted = predicted_array[
        :, :, alignment_start : alignment_start + valid_frames
    ]
    aligned_observed = observed_array[:, :, :valid_frames]
    differences = aligned_predicted - aligned_observed
    frame_l2 = np.sqrt(
        np.sum(np.square(differences), axis=(1, 3, 4))
    ).reshape(-1)

    predicted_vectors = np.moveaxis(aligned_predicted, 2, 1).reshape(
        aligned_predicted.shape[0],
        valid_frames,
        -1,
    )
    observed_vectors = np.moveaxis(aligned_observed, 2, 1).reshape(
        aligned_observed.shape[0],
        valid_frames,
        -1,
    )
    dot_products = np.sum(predicted_vectors * observed_vectors, axis=2)
    predicted_norms = np.linalg.norm(predicted_vectors, axis=2)
    observed_norms = np.linalg.norm(observed_vectors, axis=2)
    denominator = predicted_norms * observed_norms
    cosine_similarity = np.divide(
        dot_products,
        denominator,
        out=np.zeros_like(dot_products),
        where=denominator > 0,
    )
    both_zero = (predicted_norms == 0) & (observed_norms == 0)
    cosine_similarity[both_zero] = 1.0
    cosine_distances = 1.0 - cosine_similarity

    return {
        "available": True,
        "alignment_start": alignment_start,
        "predicted_frames": predicted_frames,
        "observed_frames": observed_frames,
        "valid_frames": valid_frames,
        "mean_l2": float(np.mean(frame_l2)),
        "p95_l2": float(np.percentile(frame_l2, 95)),
        "max_l2": float(np.max(frame_l2)),
        "mean_cosine_distance": float(np.mean(cosine_distances)),
        "predicted_sha256": _array_sha256(aligned_predicted),
        "observed_sha256": _array_sha256(aligned_observed),
    }


def _array_sha256(values: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(values, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(b"float64|")
    digest.update(
        ",".join(str(size) for size in contiguous.shape).encode("ascii")
    )
    digest.update(b"|")
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


class PredictionFidelityState:
    """Owns the compact pending prediction used by the next cache request."""

    def __init__(self) -> None:
        self.pending_latents: Any | None = None
        self.pending_decision_id: int | None = None
        self.pending_alignment_start = 0

    def stage(self, predicted_latents: Any, decision_id: int) -> None:
        self.pending_latents = predicted_latents
        self.pending_decision_id = int(decision_id)
        self.pending_alignment_start = 1 if decision_id == 0 else 0

    def consume(
        self,
        observed_latents: Any | None,
        decision_id: int,
    ) -> dict[str, object] | None:
        try:
            if self.pending_latents is None:
                return None
            if self.pending_decision_id != decision_id:
                raise ValueError(
                    "pending prediction does not match cache decision"
                )
            if observed_latents is None:
                return None
            return summarize_prediction_fidelity(
                self.pending_latents,
                observed_latents,
                alignment_start=self.pending_alignment_start,
            )
        finally:
            self.clear()

    def clear(self) -> None:
        self.pending_latents = None
        self.pending_decision_id = None
        self.pending_alignment_start = 0


def assemble_generate_response(
    response_fields: Mapping[str, Any],
    *,
    model_compute_seconds: float,
    timing_spans: Mapping[str, object],
    tracer_timing_spans: Mapping[str, object],
) -> dict[str, Any]:
    """Attach model and tracer timing without mixing their cost fields."""

    response = dict(response_fields)
    response["server_compute_seconds"] = float(model_compute_seconds)
    response["timing_spans"] = preserve_stage_timing_aliases(timing_spans)
    response["tracer_timing_spans"] = dict(tracer_timing_spans)
    response["timing_semantics"] = _timing_semantics_marker()
    return response


def assemble_cache_response(
    response_fields: Mapping[str, Any],
    *,
    model_compute_seconds: float,
    timing_spans: Mapping[str, object],
    tracer_timing_spans: Mapping[str, object],
    prediction_fidelity: dict[str, object] | None,
) -> dict[str, Any]:
    """Attach cache fidelity and separate model/tracer timing fields."""

    response = dict(response_fields)
    response["server_compute_seconds"] = float(model_compute_seconds)
    response["timing_spans"] = preserve_stage_timing_aliases(timing_spans)
    response["tracer_timing_spans"] = dict(tracer_timing_spans)
    response["prediction_fidelity"] = prediction_fidelity
    response["timing_semantics"] = _timing_semantics_marker()
    return response


def predicate_transition(
    before: dict[str, object],
    after: dict[str, object],
) -> dict[str, object]:
    from_stage = before.get("stage")
    to_stage = after.get("stage")
    before_predicates = before.get("predicates", [])
    after_predicates = after.get("predicates", [])

    return {
        "changed": (
            from_stage != to_stage
            or list(before_predicates) != list(after_predicates)
        ),
        "from_stage": from_stage,
        "to_stage": to_stage,
    }
