"""Options that keep the teacher's targets informative: unit prototypes, warmup."""

from types import SimpleNamespace

import pytest
import torch
from timm.models.vision_transformer import VisionTransformer

from stable_pretraining.methods import DINOv2, DINOv3, iBOT
from stable_pretraining.methods._common import _teacher_temperature

from .smoke import _images, _vit


def _build(cls, **kwargs):
    torch.manual_seed(0)
    vit = _vit()
    if cls is iBOT:  # no local crops: a fixed image size
        vit = VisionTransformer(
            img_size=32, patch_size=8, embed_dim=24, depth=1, num_heads=3, num_classes=0
        )
    return cls(
        encoder_name=vit,
        projector_hidden_dim=16,
        projector_bottleneck_dim=8,
        n_cls_prototypes=16,
        n_patch_prototypes=8,
        image_size=32,
        **kwargs,
    )


@pytest.mark.parametrize("cls", [DINOv2, DINOv3, iBOT])
def test_unit_prototypes_give_cosines(cls):
    model = _build(cls, unit_prototypes=True)
    for head in (model.cls_head, model.patch_head):
        with torch.no_grad():
            head.student[-1].weight.mul_(5)  # the length has no effect
            x = torch.randn(32, 24)
            assert head.student(x).abs().max() <= 1 + 1e-5
    out = model(global_views=[_images(0), _images(1)])
    out.loss.backward()
    assert model.cls_head.student[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("cls", [DINOv2, DINOv3])
def test_defaults_are_unchanged(cls):
    model = _build(cls)
    assert type(model.cls_head.student[-1]) is torch.nn.Linear
    assert _teacher_temperature(model) == model.temperature_teacher


@pytest.mark.parametrize(
    "epoch, expected", [(0, 0.04), (5, 0.055), (10, 0.07), (99, 0.07)]
)
def test_temperature_warmup(epoch, expected):
    module = SimpleNamespace(
        temperature_teacher=0.07,
        warmup_temperature_teacher=0.04,
        warmup_epochs_temperature_teacher=10,
        current_epoch=epoch,
    )
    assert _teacher_temperature(module) == pytest.approx(expected)
