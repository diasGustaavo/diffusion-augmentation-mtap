"""Safety checks for the new extension, independent of pretrained downloads."""
import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf

from backbone_models import build_classifier, ClassPositionEmbedding, vit_features
from backbone_pilot import atomic_weights, load_weights


def test_vit_base_dimensions_and_linear_head():
    model = build_classifier("vit_b16", 5, compile_model=False)
    assert model.get_layer("patch_projection").filters == 768
    assert model.get_layer("patch_projection").kernel_size == (16, 16)
    assert len([layer for layer in model.layers if layer.name.endswith("_attention")]) == 12
    assert model.get_layer("encoder_0_attention").num_heads == 12
    assert model.get_layer("encoder_0_mlp1").units == 3072
    assert model.get_layer("predictions").units == 5
    assert 85_000_000 < model.count_params() < 86_000_000
    tf.keras.backend.clear_session()


def small_model():
    inputs = tf.keras.Input((3,))
    return tf.keras.Model(inputs, tf.keras.layers.Dense(2, name="head")(inputs))


def test_atomic_weights_roundtrip_and_identity(tmp_path):
    model = small_model()
    expected = [weight.numpy().copy() for weight in model.weights]
    path = tmp_path / "weights.h5"
    atomic_weights(model, path, "abc")
    for weight in model.weights:
        weight.assign(tf.zeros_like(weight))
    load_weights(model, path, "abc")
    for actual, original in zip(model.weights, expected):
        np.testing.assert_array_equal(actual.numpy(), original)
    with unittest.TestCase().assertRaisesRegex(ValueError, "identity"):
        load_weights(model, path, "different")
    with h5py.File(path) as handle:
        assert "optimizer" not in handle
    assert not path.with_suffix(".tmp.h5").exists()


def test_disk_guard_rejects_before_writing(tmp_path):
    import backbone_pilot
    from collections import namedtuple
    usage = namedtuple("usage", "total used free")
    with patch.object(backbone_pilot.shutil, "disk_usage", return_value=usage(100, 99, 1)):
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "reserve"):
            atomic_weights(small_model(), tmp_path / "weights.h5", "abc")
    assert not list(tmp_path.iterdir())


def test_vit_token_is_first_and_has_positions():
    layer = ClassPositionEmbedding()
    result = layer(tf.zeros((2, 196, 768)))
    assert result.shape == (2, 197, 768)
    assert layer.cls.shape == (1, 1, 768)
    assert layer.positions.shape == (1, 197, 768)


def test_no_pretrained_model_or_invalid_accumulation():
    with unittest.TestCase().assertRaises(ValueError):
        build_classifier("vit_b16", 5, microbatch=3)
    with unittest.TestCase().assertRaises(ValueError):
        build_classifier("unknown", 5)


class ExtensionSafetyTests(unittest.TestCase):
    def test_dimensions(self):
        test_vit_base_dimensions_and_linear_head()

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            test_atomic_weights_roundtrip_and_identity(Path(directory))

    def test_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            test_disk_guard_rejects_before_writing(Path(directory))

    def test_tokens(self):
        test_vit_token_is_first_and_has_positions()

    def test_rejections(self):
        test_no_pretrained_model_or_invalid_accumulation()

    def test_cnn_heads_are_linear_and_backbones_trainable(self):
        for name, lower, upper in (("efficientnetv2b0", 5_000_000, 7_000_000),
                                   ("resnet50", 23_000_000, 24_000_000)):
            model = build_classifier(name, 5, compile_model=False)
            heads = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]
            assert len(heads) == 1 and heads[0].name == "predictions"
            assert lower < model.count_params() < upper
            assert len(model.trainable_weights) > 10
            assert model.output_shape == (None, 5)
            tf.keras.backend.clear_session()

    def test_failed_atomic_replacement_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            model = small_model()
            path = Path(directory) / "weights.h5"
            atomic_weights(model, path, "abc")
            original = path.read_bytes()
            with patch("backbone_pilot.os.replace", side_effect=OSError("simulated interruption")):
                with self.assertRaises(OSError):
                    atomic_weights(model, path, "abc")
            assert path.read_bytes() == original
            load_weights(model, path, "abc")


if __name__ == "__main__":
    unittest.main()
