from __future__ import annotations

import unittest

import numpy as np

from horizon_preflight.tracing import (
    classify_execution_end,
    predicate_transition,
    summarize_prediction_fidelity,
)


class TracingTests(unittest.TestCase):
    def test_classify_execution_end_distinguishes_causes(self) -> None:
        self.assertEqual(
            classify_execution_end(10, 10, 10, 800, False),
            "chunk_exhausted",
        )
        self.assertEqual(
            classify_execution_end(3, 10, 3, 4, True),
            "environment_done",
        )
        self.assertEqual(
            classify_execution_end(10, 28, 10, 10, False),
            "step_cap",
        )
        self.assertEqual(
            classify_execution_end(4, 8, 20, 800, False),
            "interrupted",
        )

    def test_classify_execution_end_prefers_earlier_causes(self) -> None:
        self.assertEqual(
            classify_execution_end(10, 10, 10, 10, True),
            "environment_done",
        )
        self.assertEqual(
            classify_execution_end(10, 10, 10, 10, False),
            "step_cap",
        )

    def test_prediction_fidelity_aligns_first_frame_shift(self) -> None:
        predicted = np.array(
            [10.0, 1.0, 2.0, 3.0],
            dtype=np.float64,
        ).reshape(1, 1, 4, 1, 1)
        observed = np.array(
            [1.0, 2.0, 3.0],
            dtype=np.float64,
        ).reshape(1, 1, 3, 1, 1)
        result = summarize_prediction_fidelity(
            predicted,
            observed,
            alignment_start=1,
        )

        self.assertIsNotNone(result)
        if result is None:
            self.fail("expected aligned prediction fidelity")
        self.assertEqual(result["valid_frames"], 3)
        self.assertEqual(result["alignment_start"], 1)
        self.assertAlmostEqual(
            float(result["mean_l2"]),
            0.0,
            delta=1e-12,
        )

    def test_prediction_fidelity_preserves_channel_and_frame_axes(self) -> None:
        predicted = np.array(
            [
                [
                    [[[1.0]], [[1.0]], [[0.0]]],
                    [[[0.0]], [[2.0]], [[3.0]]],
                ]
            ],
            dtype=np.float64,
        )
        observed = np.array(
            [
                [
                    [[[0.0]], [[3.0]], [[4.0]]],
                    [[[1.0]], [[2.0]], [[0.0]]],
                ]
            ],
            dtype=np.float64,
        )

        result = summarize_prediction_fidelity(predicted, observed)

        self.assertIsNotNone(result)
        if result is None:
            self.fail("expected prediction fidelity summary")
        self.assertEqual(result["predicted_frames"], 3)
        self.assertEqual(result["observed_frames"], 3)
        self.assertEqual(result["valid_frames"], 3)
        self.assertAlmostEqual(
            float(result["mean_l2"]),
            2.804737854124365,
            delta=1e-9,
        )
        self.assertAlmostEqual(float(result["p95_l2"]), 4.7, delta=1e-9)
        self.assertAlmostEqual(float(result["max_l2"]), 5.0, delta=1e-9)
        self.assertAlmostEqual(
            float(result["mean_cosine_distance"]),
            0.7105856192918469,
            delta=1e-9,
        )

    def test_prediction_fidelity_fingerprints_aligned_arrays(self) -> None:
        predicted = np.array([1.0, 2.0]).reshape(1, 1, 2, 1, 1)
        observed = np.array([3.0, 4.0]).reshape(1, 1, 2, 1, 1)

        result = summarize_prediction_fidelity(predicted, observed)

        self.assertIsNotNone(result)
        if result is None:
            self.fail("expected prediction fidelity summary")
        self.assertEqual(
            result.get("predicted_sha256"),
            "c4ccc91d6d33428394151a91ebdd44234612cac52770f12575762c161f519df2",
        )
        self.assertEqual(
            result.get("observed_sha256"),
            "e9484613f89927e506f82c3e786a98a2d12943fab5235e18f786e7b1dd88034d",
        )

    def test_predicate_transition_identifies_stage_change(self) -> None:
        before = {"stage": 0, "predicates": [False, False]}
        after = {"stage": 1, "predicates": [True, False]}
        result = predicate_transition(before, after)

        self.assertIs(result["changed"], True)
        self.assertEqual(result["from_stage"], 0)
        self.assertEqual(result["to_stage"], 1)

    def test_prediction_fidelity_returns_none_without_aligned_frames(self) -> None:
        predicted = np.zeros((1, 1, 1, 1, 1), dtype=np.float32)
        observed = np.ones((1, 1, 2, 1, 1), dtype=np.float32)

        result = summarize_prediction_fidelity(
            predicted,
            observed,
            alignment_start=1,
        )

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
