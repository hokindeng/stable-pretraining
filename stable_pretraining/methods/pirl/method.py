"""PIRL: Pretext-Invariant Representation Learning.

NCE-based memory-bank method that trains the encoder so that an image and
its *jigsaw-shuffled* version share the same representation. The original
image embedding goes into the memory bank; the shuffled-patch embedding is
the query and matched against the bank as positive.

References:
    Misra, van der Maaten. "Self-Supervised Learning of Pretext-Invariant
    Representations." CVPR 2020. https://arxiv.org/abs/1912.01991
"""

from typing import Optional, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import pirl
from .meta import META

__all__ = ["PIRL", "PIRLOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
PIRLOutput = MethodOutput


class PIRL(Method):
    """PIRL: jigsaw-invariant memory-bank SSL :cite:`misra2020self`.

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dim: Output projection dim (default 128).
    :param queue_length: Memory bank size (default 16384; paper used full
        dataset, but a queue works as an approximation).
    :param temperature: NCE temperature (default 0.07).
    :param lambda_pirl: Weight on the (jigsaw, original) loss vs (jigsaw,
        shuffled-elsewhere) (default 0.5).
    :param jigsaw_grid: Grid size for the jigsaw transform (default 3).
    :param memory_size: Number of training images. Gives every image a slot in a
        memory bank, as in the paper, instead of the queue; batches then need
        ``"sample_idx"`` (default ``None``: the queue).
    :param memory_negatives: Negatives drawn from the memory bank at each step
        (default 32000, as in the paper).
    :param memory_momentum: Weight of the old value when a slot is updated
        (default 0.5, as in the paper).
    :param head_norm: Batch-normalize the features (no scale, no shift) in front
        of the projection heads (default ``False``). Recommended for backbones
        without batch normalization, such as ViTs: their features share a large
        common part, and training can collapse onto it.
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Example::

        model = PIRL(encoder_name="resnet18", low_resolution=True)
        out = model(images)  # train mode: runs forward.pirl with stage "fit"
        out.loss.backward()

        model.eval()
        features = model(images).embedding  # eval: out.loss is None

    ``model(view1, view2)`` is also accepted: PIRL is single-augmentation, so
    the jigsaw is built from ``view1`` and ``view2`` is ignored.
    """

    forward_fn = pirl
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dim: int = 128,
        queue_length: int = 16384,
        temperature: float = 0.07,
        lambda_pirl: float = 0.5,
        jigsaw_grid: int = 4,
        memory_size: Optional[int] = None,
        memory_negatives: int = 32000,
        memory_momentum: float = 0.5,
        head_norm: bool = False,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        if isinstance(encoder_name, str):
            self.backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            self.backbone = encoder_name

        with torch.no_grad():
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim
        self.temperature = temperature
        self.lambda_pirl = lambda_pirl
        self.jigsaw_grid = jigsaw_grid

        # Two projection heads: one for original images, one for the jigsaw.
        self.proj_image = nn.Linear(embed_dim, projector_dim, bias=False)
        self.proj_jigsaw = nn.Linear(embed_dim, projector_dim, bias=False)
        if head_norm:
            self.proj_image, self.proj_jigsaw = (
                nn.Sequential(nn.BatchNorm1d(embed_dim, affine=False), head)
                for head in (self.proj_image, self.proj_jigsaw)
            )

        self.memory_negatives = memory_negatives
        self.memory_momentum = memory_momentum
        if memory_size is None:
            self.queue = UnsortedQueue(
                max_length=queue_length, shape=(projector_dim,), dtype=torch.float32
            )
        else:
            slots = torch.randn(memory_size, projector_dim)
            self.register_buffer("memory", nn.functional.normalize(slots, dim=-1))
