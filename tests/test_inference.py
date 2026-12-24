"""The saved-model contract: loading, reloading, input checks and the prediction format."""
from __future__ import annotations

import json
import re
import shutil

import numpy as np
import pytest
from PIL import Image

from backend.inference import Classifier, ClassifierNotReady, InvalidImage
from conftest import TEST_INPUT, image_bytes


def test_prediction_has_one_probability_per_class(classifier):
    r = classifier.predict(image_bytes())
    assert list(r["probabilities"]) == classifier.class_names
    assert sum(r["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert r["label"] == max(r["probabilities"], key=r["probabilities"].get)
    assert r["confidence"] == r["probabilities"][r["label"]]
    assert r["stand_in"] is True


def test_reloaded_model_matches_the_model_in_memory(classifier, model_dir):
    reloaded = Classifier.load(model_dir)
    data = image_bytes(color=(20, 160, 90))
    x = classifier.to_array(data)
    before = np.asarray(classifier.model(x, training=False))
    after = np.asarray(reloaded.model(x, training=False))
    np.testing.assert_allclose(before, after, atol=1e-6)


def test_png_rgba_and_grayscale_photos_are_accepted(classifier):
    for data in (image_bytes("PNG", mode="RGBA", color=(10, 20, 30, 128)), image_bytes("PNG", mode="L"),
                 image_bytes("WEBP")):
        assert classifier.to_array(data).shape == (1, *TEST_INPUT, 3)


def test_phone_rotation_is_applied(classifier):
    img = Image.new("RGB", (40, 20), (255, 0, 0))
    img.paste((0, 0, 255), (20, 0, 40, 20))              # left half red, right half blue
    exif = Image.Exif()
    exif[0x0112] = 6                                     # EXIF orientation: rotate 90 degrees clockwise to view
    import io
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif, quality=95)
    x = classifier.to_array(buf.getvalue())[0]
    top_right, bottom_left = x[4, TEST_INPUT[1] - 5], x[TEST_INPUT[0] - 5, 4]
    assert top_right[0] > 150 and top_right[2] < 100     # upright: the red half is now on top
    assert bottom_left[2] > 150 and bottom_left[0] < 100


@pytest.mark.parametrize("data, message", [
    (b"", "empty"),
    (b"just some text, not a photo", "not a readable image"),
    (image_bytes("GIF", mode="L"), "Unsupported image type (GIF)"),
], ids=["empty", "text", "gif"])
def test_bad_uploads_are_rejected(classifier, data, message):
    with pytest.raises(InvalidImage, match=re.escape(message)):
        classifier.predict(data)


def test_huge_images_are_rejected_before_decoding(classifier):
    data = image_bytes("PNG", size=(9000, 9000), mode="1")   # 81 megapixels, a small file
    with pytest.raises(InvalidImage, match="too large"):
        classifier.predict(data)


def test_missing_files_give_a_clear_error(tmp_path):
    with pytest.raises(ClassifierNotReady, match="waste_classifier.keras and classifier_meta.json not found"):
        Classifier.load(tmp_path)


@pytest.mark.parametrize("change, message", [
    ({"class_names": ["cardboard", "glass"]}, "6 outputs"),
    ({"input_size": [64, 64]}, "expects input"),
    ({"preprocessing": "mobilenet_v2"}, "inside_model"),
])
def test_metadata_must_match_the_model(model_dir, tmp_path, change, message):
    folder = tmp_path / "copy"
    shutil.copytree(model_dir, folder)
    meta = json.loads((folder / "classifier_meta.json").read_text())
    meta.update(change)
    (folder / "classifier_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ClassifierNotReady, match=message):
        Classifier.load(folder)


def test_the_unsure_threshold_comes_from_the_metadata(model_dir, tmp_path):
    folder = tmp_path / "with-threshold"
    shutil.copytree(model_dir, folder)
    meta = json.loads((folder / "classifier_meta.json").read_text(encoding="utf-8"))
    (folder / "classifier_meta.json").write_text(json.dumps({**meta, "low_confidence_threshold": 0.99}),
                                                 encoding="utf-8")
    r = Classifier.load(folder).predict(image_bytes())            # the untrained stand-in is never 99% sure
    assert r["low_confidence"] is True and r["low_confidence_threshold"] == 0.99
    (folder / "classifier_meta.json").write_text(json.dumps({**meta, "low_confidence_threshold": 1.5}),
                                                 encoding="utf-8")
    with pytest.raises(ClassifierNotReady, match="between 0 and 1"):
        Classifier.load(folder)


def test_without_a_threshold_nothing_is_marked_unsure(classifier):
    r = classifier.predict(image_bytes())
    assert r["low_confidence"] is False and r["low_confidence_threshold"] is None
