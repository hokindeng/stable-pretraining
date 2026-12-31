"""Numerical and API tests for PIRL and its forward function ``forward.pirl``."""

import copy
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import stable_pretraining as spt
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.methods import PIRL
from stable_pretraining.methods.pirl.forward import _shuffle_patches

pytestmark = pytest.mark.unit

B = 4


def _backbone() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 6, 3, padding=1),
        nn.BatchNorm2d(6),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def _model(**kwargs) -> PIRL:
    torch.manual_seed(0)
    config = dict(projector_dim=8, queue_length=32, jigsaw_grid=2)
    config.update(kwargs)
    model = PIRL(encoder_name=_backbone(), **config)
    model.log = Mock()
    return model


def _images(seed=1, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, 3, 8, 8, generator=g, dtype=dtype)


def _reference_loss(model, images, keys, temperature, lam, seed):
    """Independent float64 NCE terms of PIRL (jigsaw->image, image->image)."""
    torch.manual_seed(seed)
    jigsaw = _shuffle_patches(images, grid=model.jigsaw_grid)
    with torch.no_grad():
        z_img = F.normalize(model.proj_image(model.backbone(images)), dim=-1)
        z_jig = F.normalize(model.proj_jigsaw(model.backbone(jigsaw)), dim=-1)
    # The bank stores float32 copies of the image projections.
    new_keys = z_img.to(torch.float32).to(z_img.dtype)
    keys = new_keys if keys is None else torch.cat([keys, new_keys])

    def nce(query, positive):
        logits = torch.cat(
            [(query * positive).sum(-1, keepdim=True), query @ keys.T], dim=1
        )
        return -torch.log_softmax(logits / temperature, dim=1)[:, 0].mean()

    return lam * nce(z_jig, z_img) + (1 - lam) * nce(z_img, z_img), keys


def test_loss_matches_float64_reference_with_empty_and_filled_bank():
    model = _model(temperature=0.2, lambda_pirl=0.3).double().train()
    first, second = _images(1, torch.float64), _images(2, torch.float64)

    torch.manual_seed(7)
    out = model({"image": first}, stage="fit")
    expected, keys = _reference_loss(model, first, None, 0.2, 0.3, seed=7)
    torch.testing.assert_close(out["loss"], expected, rtol=1e-10, atol=1e-10)

    torch.manual_seed(8)
    out = model({"image": second}, stage="fit")
    expected, _ = _reference_loss(model, second, keys, 0.2, 0.3, seed=8)
    torch.testing.assert_close(out["loss"], expected, rtol=1e-10, atol=1e-10)
    assert model.queue.get().shape == (2 * B, 8)


def test_training_returns_image_embedding_and_label_and_fills_the_bank():
    model = _model().train()
    images = _images()
    out = model({"image": images, "label": torch.arange(B)}, stage="fit")
    torch.testing.assert_close(out["embedding"], model.backbone(images))
    assert out["label"].tolist() == list(range(B))
    assert model.queue.get().shape == (B, 8)
    out["loss"].backward()
    for head in (model.proj_image, model.proj_jigsaw, model.backbone):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters()
        )


def test_multi_view_batch_uses_the_first_view_only():
    model = _model().train()
    images = _images()
    a, b = copy.deepcopy(model), copy.deepcopy(model)
    torch.manual_seed(3)
    single = a({"image": images}, stage="fit")
    torch.manual_seed(3)
    multi = b({"views": [{"image": images}, {"image": _images(9)}]}, stage="fit")
    for key in ("loss", "embedding"):
        torch.testing.assert_close(multi[key], single[key], rtol=0, atol=0)
    # The tensor call trains on (view1, view2), ignoring view2 the same way;
    # a single tensor only embeds (as before the method-folder reorganisation).
    c, d = copy.deepcopy(model), copy.deepcopy(model)
    torch.manual_seed(3)
    two = c(images, _images(9))
    torch.testing.assert_close(two.loss, single["loss"], rtol=0, atol=0)
    one = d(images)
    assert one.loss is None
    assert d.queue.get().shape[0] == 0


def test_evaluation_returns_embedding_only_and_keeps_the_bank():
    model = _model().eval()
    images = _images()
    with torch.no_grad():
        out = model({"image": images, "label": torch.arange(B)}, stage="validate")
        tensor = model(images, _images(2))
    assert set(out) == {"embedding", "label"}
    torch.testing.assert_close(out["embedding"], model.backbone(images))
    assert tensor.loss is None
    assert model.queue.get().shape[0] == 0


def test_jigsaw_permutes_whole_patches():
    images = torch.arange(2 * 1 * 4 * 4, dtype=torch.float32).reshape(2, 1, 4, 4)
    torch.manual_seed(0)
    jigsaw = _shuffle_patches(images, grid=2)
    for image, shuffled in zip(images, jigsaw):
        patches = {
            tuple(p.flatten().tolist())
            for p in image[0].unfold(0, 2, 2).unfold(1, 2, 2).reshape(4, 2, 2)
        }
        shuffled_patches = {
            tuple(p.flatten().tolist())
            for p in shuffled[0].unfold(0, 2, 2).unfold(1, 2, 2).reshape(4, 2, 2)
        }
        assert patches == shuffled_patches


def test_composable_module_matches_the_class():
    model = _model().train()
    reference = copy.deepcopy(model)
    module = spt.Module(
        forward=spt.forward.pirl,
        backbone=copy.deepcopy(model.backbone),
        proj_image=copy.deepcopy(model.proj_image),
        proj_jigsaw=copy.deepcopy(model.proj_jigsaw),
        queue=UnsortedQueue(max_length=32, shape=(8,), dtype=torch.float32),
        temperature=model.temperature,
        lambda_pirl=model.lambda_pirl,
        jigsaw_grid=model.jigsaw_grid,
    )
    module.log = Mock()
    assert spt.forward.pirl is PIRL.forward_fn
    for seed in (0, 1):  # second step reads the bank filled by the first
        batch = {"image": _images(seed + 1)}
        torch.manual_seed(seed)
        expected = reference(dict(batch), stage="fit")
        torch.manual_seed(seed)
        got = module(dict(batch), stage="fit")
        for key in ("loss", "embedding"):
            torch.testing.assert_close(got[key], expected[key], rtol=0, atol=0)


def test_memory_bank_matches_the_paper_and_moves_only_the_batch_slots():
    model = _model(memory_size=10, memory_negatives=6, temperature=0.2).train()
    assert not hasattr(model, "queue")
    images, idx = _images(), torch.tensor([7, 0, 3, 9])
    before = model.memory.clone()

    torch.manual_seed(5)
    out = model({"image": images, "sample_idx": idx}, stage="fit")
    torch.manual_seed(5)
    jigsaw = _shuffle_patches(images, grid=model.jigsaw_grid)
    negatives = before[torch.randint(10, (6,))]
    z_img = F.normalize(model.proj_image(model.backbone(images)), dim=-1).detach()
    z_jig = F.normalize(model.proj_jigsaw(model.backbone(jigsaw)), dim=-1).detach()

    def nce(z):
        logits = torch.cat(
            [(z * before[idx]).sum(-1, keepdim=True), z @ negatives.T], 1
        )
        return -torch.log_softmax(logits / 0.2, dim=1)[:, 0].mean()

    torch.testing.assert_close(
        out["loss"].detach(), 0.5 * nce(z_jig) + 0.5 * nce(z_img)
    )

    expected = before.clone()
    expected[idx] = F.normalize(0.5 * before[idx] + 0.5 * z_img, dim=-1)
    torch.testing.assert_close(model.memory, expected)
    out["loss"].backward()
    assert model.proj_image.weight.grad.abs().sum() > 0


def test_memory_bank_needs_sample_indices():
    model = _model(memory_size=10, memory_negatives=6).train()
    with pytest.raises(ValueError, match="sample_idx"):
        model({"image": _images()}, stage="fit")


def test_head_norm_centers_the_features_of_both_heads():
    model = _model(head_norm=True).train()
    seen = []
    for head in (model.proj_image, model.proj_jigsaw):
        head[1].register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    model({"image": _images()}, stage="fit")["loss"].backward()
    assert len(seen) == 2
    for features in seen:
        torch.testing.assert_close(
            features.mean(0), torch.zeros(model.embed_dim), atol=1e-5, rtol=0
        )
