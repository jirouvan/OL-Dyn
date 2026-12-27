"""Synthetic checks for the paper's local tilt metrics. No dataset required."""

import unittest

import numpy as np

from oldyn.metrics import TiltMetrics, score_frame


def frame(angles, classes=None, valid=None):
    theta = np.asarray([angles], dtype=np.float64)
    return {
        "theta_deg": theta,
        "semantic": np.ones_like(theta, dtype=np.uint8) if classes is None else np.array([classes]),
        "valid": np.ones_like(theta, dtype=bool) if valid is None else np.array([valid]),
    }


class TiltMetricTests(unittest.TestCase):
    def test_fixed_domain_and_conditional_error(self):
        ref = frame([10, 10, 10, 10, 0, 0, np.nan],
                    [1, 2, 3, 4, 0, 255, 4], [1, 1, 1, 1, 0, 0, 0])
        ref["semantic_map"] = ref.pop("semantic")
        ref["semantic_valid"] = ref["semantic_map"] != 255
        pred = frame([12, 2, 10, 10, 0, 0, 0],
                     [1, 2, 2, 4, 1, 1, 4], [1, 1, 1, 0, 1, 1, 1])
        result = score_frame(ref, pred)
        self.assertEqual(result["reference_pixels"], 4)
        self.assertEqual(result["paired_pixels"], 2)
        self.assertEqual(result["success_pixels"], 1)
        self.assertEqual(result["success_at_5"], 0.25)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["mae_deg"], 5.0)

    def test_inclusive_threshold_and_angle_range(self):
        ref = frame([5, 85, 0, 0, 0, 90, 90])
        pred = frame([0, 90, np.nextafter(5.0, 6.0), -1, np.nan, 91, np.inf])
        result = score_frame(ref, pred)
        self.assertEqual(result["success_at_5"], 2 / 7)
        self.assertEqual(result["coverage"], 3 / 7)

    def test_macro_success_and_pooled_metrics(self):
        scores = TiltMetrics()
        # Family A has 1 success in 4 eligible pixels across two frames.
        scores.update(frame([0]), frame([1]), family_id="A", frame_index=3)
        scores.update(frame([0, 0, 0]), frame([10, 10, 0], valid=[1, 1, 0]),
                      family_id="A", frame_index=4)
        scores.update(frame([0]), frame([3]), family_id="B", frame_index=3)
        scores.update(frame([0], valid=[0]), None, family_id="C", frame_index=3)
        result = scores.compute()
        self.assertEqual(result["by_family"]["A"]["success_at_5"], 1 / 4)
        self.assertIsNone(result["by_family"]["C"]["success_at_5"])
        self.assertEqual(result["success_at_5"], (1 / 4 + 1) / 2)
        self.assertEqual(result["pooled_success_at_5"], 2 / 5)
        self.assertEqual(result["coverage"], 4 / 5)
        self.assertEqual(result["mae_deg"], (1 + 10 + 10 + 3) / 4)

    def test_sequence_warmup_and_missing_frame(self):
        scores = TiltMetrics()
        ref = frame([20, 30])
        for last in (ref, None):
            for index in range(4):
                scores.update(ref, ref if index < 3 else last, family_id="A", frame_index=index)
        result = scores.compute()
        self.assertEqual(result["warmup_frames"], 6)
        self.assertEqual(result["scored_frames"], 2)
        self.assertEqual(result["missing_predictions"], 1)
        self.assertEqual(result["reference_pixels"], 4)
        self.assertEqual(result["success_at_5"], 0.5)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["mae_deg"], 0.0)

    def test_empty_denominators(self):
        empty = TiltMetrics().compute()
        for key in ("success_at_5", "pooled_success_at_5", "coverage", "mae_deg"):
            self.assertIsNone(empty[key])
        missing = score_frame(frame([0]), None)
        self.assertEqual(missing["success_at_5"], 0)
        self.assertEqual(missing["coverage"], 0)
        self.assertIsNone(missing["mae_deg"])

    def test_malformed_frame_does_not_change_counts(self):
        scores = TiltMetrics()
        for ref, pred in ((frame([np.nan]), None), (frame([0], [255]), None),
                          (frame([0]), frame([0, 0])), (frame([0]), frame([0], valid=[2]))):
            with self.assertRaises(ValueError):
                scores.update(ref, pred, family_id="A", frame_index=3)
        self.assertEqual(scores.compute()["scored_frames"], 0)


if __name__ == "__main__":
    unittest.main()
