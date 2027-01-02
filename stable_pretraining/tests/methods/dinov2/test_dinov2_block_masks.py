"""The official block masks as an option of DINOv2, DINOv3 and iBOT."""

from types import SimpleNamespace

import pytest
import torch

from stable_pretraining.methods import DINOv2, DINOv3, iBOT
from stable_pretraining.methods._common import _student_patch_mask

from .smoke import _images
from .test_dinov2_teacher_targets import _build


def _mask(n_images=64, **settings):
    student = SimpleNamespace(patch_embed=SimpleNamespace(patch_size=(16, 16)))
    module = SimpleNamespace(backbone=SimpleNamespace(student=student), **settings)
    return _student_patch_mask(module, torch.zeros(n_images, 3, 224, 224))


def test_default_hides_the_same_number_in_every_image():
    mask = _mask(mask_ratio=0.3)
    assert mask.shape == (64, 196)
    assert (mask.sum(1) == round(0.3 * 196)).all()


def test_block_masks_leave_half_of_the_images_whole():
    torch.manual_seed(0)
    mask = _mask(
        mask_ratio=0.3, mask_ratio_min_max=(0.1, 0.5), mask_sample_probability=0.5
    )
    assert mask.dtype == torch.get_default_dtype()
    assert set(mask.unique().tolist()) == {0.0, 1.0}
    hidden = mask.mean(1)
    assert (hidden == 0).sum() == 32
    assert 0.05 < hidden[hidden > 0].min() and hidden.max() <= 0.5
    # blocks: most right-hand neighbors of a hidden patch are hidden too
    grid = mask.view(64, 14, 14)
    assert (grid[..., 1:] * grid[..., :-1]).sum() / grid[..., :-1].sum() > 0.7


@pytest.mark.parametrize("cls", [DINOv2, DINOv3, iBOT])
def test_training_step_with_block_masks(cls):
    model = _build(cls, mask_ratio_min_max=(0.1, 0.5))
    assert _build(cls).mask_ratio_min_max is None
    out = model(global_views=[_images(0), _images(1)])
    assert out.loss.isfinite() and out.loss_patch > 0
    out.loss.backward()
    assert model.mask_token.grad.abs().sum() > 0
