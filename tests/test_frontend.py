"""CPU-only frontend checks with synthetic model outputs and no checkpoints."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from oldyn.frontend import FrozenFrontend, _restore_geometry


def geometry_prediction():
    depth = torch.tensor([[2.0, 4.0, 6.0]]).expand(3, 3)
    mask = torch.ones(3, 3, dtype=torch.bool)
    mask[0, 0] = False
    return {"depth_z": depth[None, ..., None], "mask": mask[None, ..., None],
            "conf": torch.full((1, 3, 3), 3.0)}


class FrontendTests(unittest.TestCase):
    def test_original_rays_and_mask_support(self):
        K = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]], dtype=float)
        K_net = np.diag([0.5, 0.5, 1]) @ K
        xyz, valid, conf = _restore_geometry(geometry_prediction(), K_net, K, (4, 4))
        # Corners of the top-left bilinear stencil include the invalid sample.
        self.assertFalse(valid[:2, :2].any())
        self.assertTrue(valid[2:, :].all())
        np.testing.assert_array_equal(xyz[~valid], 0)
        np.testing.assert_allclose(xyz[2, 3], [5, 2.5, 5])
        np.testing.assert_allclose(conf[valid], 0.75)

    def test_local_construction_and_single_frame(self):
        channels = (64, 128, 320, 512)
        labels = dict(enumerate(("background", "roof", "vehicle_roof", "hood", "deck")))
        segmenter = Mock()
        segmenter.config = SimpleNamespace(num_labels=5, id2label=labels,
                                           hidden_sizes=channels, depths=(3, 4, 6, 3))
        logits = torch.zeros(1, 5, 2, 2)
        logits[:, 2] = 2
        segmenter.return_value = SimpleNamespace(
            logits=logits, hidden_states=tuple(torch.ones(1, c, 2, 2) for c in channels))
        processor = Mock(return_value={"pixel_values": torch.zeros(1, 3, 4, 4)})
        geometry = Mock()
        geometry.infer.return_value = [geometry_prediction()]
        K = np.diag([2.0, 2.0, 1.0])
        preprocess = Mock(return_value=[{"intrinsics": torch.eye(3)[None]}])
        hf = SimpleNamespace(AutoImageProcessor=Mock(), SegformerForSemanticSegmentation=Mock())
        hf.AutoImageProcessor.from_pretrained.return_value = processor
        hf.SegformerForSemanticSegmentation.from_pretrained.return_value = segmenter
        models = SimpleNamespace(MapAnything=Mock())
        models.MapAnything.from_pretrained.return_value = geometry
        modules = {"transformers": hf, "mapanything.models": models,
                   "mapanything.utils.image": SimpleNamespace(preprocess_inputs=preprocess)}
        with patch.dict(sys.modules, modules), patch.dict("os.environ", OLDYN_DINOV2_SOURCE=""):
            frontend = FrozenFrontend(".", ".")
        rgb = np.zeros((4, 4, 3), np.uint8)
        result = frontend(rgb, K, [0, 1, 0], 0.125)
        self.assertEqual(result["timestamp_s"], 0.125)
        np.testing.assert_array_equal(result["g_input_C"], [0, 1, 0])
        self.assertEqual(result["semantic"].shape, (4, 4))
        np.testing.assert_array_equal(result["semantic"], 2)
        np.testing.assert_allclose(result["seg_score"], np.exp(2) / (np.exp(2) + 4))
        self.assertFalse(processor.call_args.kwargs["do_resize"])
        self.assertEqual(set(preprocess.call_args.args[0][0]), {"img", "intrinsics"})
        self.assertFalse(geometry.infer.call_args.kwargs["use_amp"])
        for i, channels_i in enumerate(channels):
            feature = result[f"feature_{i}"]
            self.assertEqual(feature.shape, (channels_i, 2, 2))
            self.assertEqual(feature.dtype, np.float32)
        self.assertEqual(result["points_C"].dtype, np.float32)
        self.assertEqual(result["geometry_valid"].dtype, np.bool_)
        self.assertEqual(result["confidence"].dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
