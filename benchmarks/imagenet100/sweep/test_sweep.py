"""Checks of the sweep's evaluation, indexing and scheduling (CPU, seconds).

Run with ``pytest benchmarks/imagenet100/sweep/test_sweep.py``.
"""

import importlib
import sys
from pathlib import Path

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


@pytest.mark.parametrize("args", [(2,), (3, 2, 1), (3, 2), (3, 3), (2, 1)])
def test_max_pooling_from_slices_matches_the_original(args):
    x = torch.randn(2, 5, 17, 16, requires_grad=True)
    expected = torch.nn.functional.max_pool2d(x, *args)
    actual = fast.max_pool2d(x, *args)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    grads = [torch.autograd.grad(y.square().sum(), x)[0] for y in (actual, expected)]
    torch.testing.assert_close(*grads)


def test_attention_in_parts_matches_the_original(monkeypatch):
    monkeypatch.setattr(fast, "ATTENTION_LIMIT", 2 * 5 * 7)
    q = torch.randn(8, 3, 5, 4, requires_grad=True)
    k, v = torch.randn(2, 8, 3, 7, 4)
    expected = fast._attention(q, k, v)
    actual = fast.attention(q, k, v)
    torch.testing.assert_close(actual, expected)
    grads = [torch.autograd.grad(y.square().sum(), q)[0] for y in (actual, expected)]
    torch.testing.assert_close(*grads)


def test_salt_masks_have_few_sizes():
    class Method:
        num_targets, context_scale, target_scale = 4, (0.85, 1.0), (0.15, 0.2)
        context_aspect_ratio, target_aspect_ratio = (1.0, 1.0), (0.75, 1.5)

    salt = importlib.import_module("stable_pretraining.methods.salt.forward")
    generate = salt._generate_masks
    draw = fast.salt_masks(getattr(generate, "__wrapped__", generate))
    for _ in range(50):
        context, target = draw(Method, 14, 14, "cpu")
        assert len(target) % fast.MASK_STEP == len(context) % fast.MASK_STEP == 0
        assert len(context) > 0
        assert not set(context.tolist()) & set(target.tolist())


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


def test_patch_masks_drawn_on_the_cpu_equal_the_original():
    masking, x = patch_masking.PatchMasking().train(), torch.randn(4, 196, 8)
    forward = type(masking).forward
    torch.manual_seed(0)
    expected = forward(masking, x, 14, 14)
    torch.manual_seed(0)
    actual = fast.sample_on_cpu(forward, False)(masking, x, 14, 14)
    assert set(actual) == set(expected)
    for key, value in expected.items():
        assert torch.equal(actual[key], value), key


@pytest.mark.parametrize("name", ["IJEPAMasking", "MultiBlockMasking"])
def test_block_masks_have_few_sizes(name):
    masking, x = getattr(patch_masking, name)().train(), torch.randn(4, 196, 8)
    forward = type(masking).forward
    original = [forward(masking, x, 14, 14) for _ in range(200)]
    ours = [fast.sample_on_cpu(forward, True)(masking, x, 14, 14) for _ in range(200)]
    for key in {"context_idx", "target_idx", "ids_keep"} & set(ours[0]):
        sizes, before = ([o[key].shape[1] for o in outs] for outs in (ours, original))
        assert all(s % fast.MASK_STEP == 0 and s > 0 for s in sizes)
        assert abs(np.mean(sizes) - np.mean(before)) < 8, key
        assert all(o[key].diff(dim=1).gt(0).all() for o in ours)  # sorted, distinct
    for out in ours:
        if "target_idx" in out:
            mask = out["mask"]
            assert mask.gather(1, out["target_idx"]).all()
            assert not mask.gather(1, out["context_idx"]).any()
        else:
            assert torch.equal(
                out["visible"],
                x.gather(1, out["ids_keep"][:, :, None].expand(-1, -1, 8)),
            )


def test_a_filling_queue_has_few_sizes():
    from stable_pretraining.callbacks.queues import UnsortedQueue

    queue, sizes = UnsortedQueue(max_length=64, shape=(1,)), []
    for step in range(20):
        assert len(fast._recent(queue)) == 0 or step
        queue.append(torch.arange(4 * step, 4 * step + 4.0)[:, None])
        recent = fast._recent(queue)
        sizes.append(len(recent))
        assert recent.max() == 4 * step + 3  # the latest entry is there
    assert sizes[:16] == [4, 8, 8, 16, 16, 16, 16, *[32] * 8, 64]
    assert sizes[16:] == [64] * 4
