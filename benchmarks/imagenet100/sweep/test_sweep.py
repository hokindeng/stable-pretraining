"""Checks of the sweep's evaluation, indexing and scheduling (CPU, seconds).

Run with ``pytest benchmarks/imagenet100/sweep/test_sweep.py``.
"""

import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).parent))

import fast  # noqa: E402
import stable_pretraining as spt  # noqa: E402
from data import eval_transform, per_class_indices, to_device  # noqa: E402
from evaluate import extract, score  # noqa: E402
from launch import assign  # noqa: E402
from stable_pretraining.backbone import patch_masking  # noqa: E402
from recipes import NOT_IMAGE_ONLY, RECIPES  # noqa: E402


def _features(per_class, noise, seed):
    generator = torch.Generator().manual_seed(seed)
    centers = torch.randn(100, 64, generator=torch.Generator().manual_seed(0))
    labels = torch.arange(100).repeat_interleave(per_class)
    x = centers[labels] + noise * torch.randn(len(labels), 64, generator=generator)
    return x, labels


def test_score_separates_good_from_random_features():
    train_x, y = _features(20, 0.3, 1)
    test_x, yt = _features(5, 0.3, 2)
    random, random_test = torch.randn_like(train_x), torch.randn_like(test_x)
    out = score(
        ({"embedding": random, "patches": train_x}, y),
        ({"embedding": random_test, "patches": test_x}, yt),
        tune=False,
    )
    assert out["patches/top1"] > 95 and out["patches/knn"] > 95
    assert out["embedding/top1"] < 5 and out["embedding/knn"] < 5
    assert out["feature"] == "patches" and out["top1"] == out["patches/top1"]


def test_score_reports_non_finite_features():
    x, y = _features(20, 0.3, 1)
    bad = x.clone()
    bad[0, 0] = float("nan")
    out = score(({"embedding": bad}, y), ({"embedding": x}, y), tune=False)
    assert out == {"embedding/finite": False}


def test_extract_keeps_order_and_ignores_padding():
    module = spt.methods.SimCLR("vit_tiny_patch16_224", projector_dims=(8, 8)).train()
    images = torch.randn(5, 3, 224, 224)
    samples = [{"image": im, "label": i} for i, im in enumerate(images)]
    loader = torch.utils.data.DataLoader(samples, batch_size=3)
    features, labels = extract(module, loader, "cpu")
    assert module.training and labels.tolist() == [0, 1, 2, 3, 4]
    module.eval()
    with torch.no_grad():
        tokens = module.backbone.forward_features(images)
        expected = module.backbone(images)
    torch.testing.assert_close(features["embedding"], expected, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(
        features["patches"], tokens[:, 1:].mean(1), atol=1e-4, rtol=1e-3
    )


def test_per_class_indices():
    labels = np.random.default_rng(0).permutation(np.arange(100).repeat(7))
    chosen = per_class_indices(labels, 0, 3)
    assert (np.bincount(labels[chosen]) == 3).all()
    assert len(per_class_indices(labels, 0, None)) == 700


def test_every_image_method_has_a_recipe():
    methods = {
        name
        for name in dir(spt.methods)  # loads the lazy names
        if isinstance(cls := getattr(spt.methods, name), type)
        and issubclass(cls, spt.methods.Method)
        and cls is not spt.methods.Method
    }
    assert methods == set(RECIPES) | set(NOT_IMAGE_ONLY)


@pytest.mark.parametrize("machines", [1, 2, 5])
def test_assign_is_complete_and_keeps_dependencies_together(machines):
    plan = assign(list(RECIPES), machines, {})
    assert sorted(sum(plan, [])) == sorted(RECIPES)
    for methods in plan:
        for method in methods:
            assert RECIPES[method].needs in (None, *methods)


def test_normalizing_on_the_device_matches_the_transform():
    image = Image.fromarray(
        np.random.default_rng(0).integers(0, 256, (260, 300, 3), np.uint8)
    )
    raw = eval_transform()({"image": image})
    expected = eval_transform(normalize=True)({"image": image})["image"]
    assert raw["image"].dtype == torch.uint8
    torch.testing.assert_close(to_device(raw, "cpu")["image"], expected)


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize("antialias", [False, True])
@pytest.mark.parametrize("size", [(6, 6), (20, 9), 28])
def test_resize_by_matrix_matches_interpolate(mode, antialias, size):
    x = torch.randn(2, 5, 14, 14, requires_grad=True)
    kwargs = dict(size=size, mode=mode, antialias=antialias)
    expected = torch.nn.functional.interpolate(x, **kwargs)
    actual = fast.interpolate(x, **kwargs)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    grads = [torch.autograd.grad(y.square().sum(), x)[0] for y in (actual, expected)]
    torch.testing.assert_close(*grads, atol=1e-4, rtol=1e-4)


def test_opencv_transforms_match_pil():
    y, x = np.mgrid[0:200, 0:200]  # smooth and colorful, as photographs are
    pixels = np.stack([x, y, 255 - (x + y) // 2], -1).astype(np.uint8)
    image = Image.fromarray(pixels)
    pairs = [
        (fast._shift_hue(image, f), v2.functional.adjust_hue(image, f))
        for f in (-0.1, 0.04, 0.1)
    ] + [
        (fast._blur(image, s), image.filter(ImageFilter.GaussianBlur(s)))
        for s in (0.1, 1.0, 2.0)
    ]
    for ours, reference in pairs:
        difference = np.asarray(ours).astype(int) - np.asarray(reference)
        assert np.abs(difference).mean() < 1.5


@pytest.mark.parametrize("name", ["PatchMasking", "IJEPAMasking", "MultiBlockMasking"])
def test_masks_sampled_on_the_cpu_equal_the_original(name):
    masking = getattr(patch_masking, name)().train()
    forward = type(masking).forward
    x = torch.randn(4, 196, 8)

    class Elsewhere(torch.Tensor):  # a CPU tensor that claims to be on a device
        device = types.SimpleNamespace(type="neuron")

    torch.manual_seed(0)
    expected = forward(masking, x, 14, 14)
    torch.manual_seed(0)
    with mock.patch.object(torch.Tensor, "to", lambda self, *_: self):
        actual = fast._sample_on_cpu(forward)(masking, x.as_subclass(Elsewhere), 14, 14)
    assert set(actual) == set(expected)
    for key, value in expected.items():
        for a, b in zip(
            *[v if isinstance(v, list) else [v] for v in (actual[key], value)]
        ):
            assert torch.equal(a.as_subclass(torch.Tensor), b), key
