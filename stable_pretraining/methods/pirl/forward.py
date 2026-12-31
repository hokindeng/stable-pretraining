"""PIRL forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.methods._common import _embed_views, _get_views_list
from stable_pretraining.utils import all_gather

__all__ = ["pirl"]


def _shuffle_patches(images: torch.Tensor, grid: int = 4) -> torch.Tensor:
    """Crop each image into a ``grid x grid`` jigsaw and randomly permute it.

    The image is resized so its side length is divisible by ``grid`` and
    then resized back, so the encoder always sees its expected size.
    """
    B, C, H, W = images.shape
    if H != W:
        raise ValueError("PIRL jigsaw assumes square images")
    target_h = (H // grid) * grid
    if target_h != H:
        images_resized = F.interpolate(
            images, size=target_h, mode="bilinear", align_corners=False
        )
    else:
        images_resized = images
    p = target_h // grid
    x = images_resized.unfold(2, p, p).unfold(3, p, p)  # [B, C, grid, grid, p, p]
    x = x.permute(0, 2, 3, 1, 4, 5).contiguous()
    x = x.view(B, grid * grid, C, p, p)
    perm = torch.stack(
        [torch.randperm(grid * grid, device=images.device) for _ in range(B)]
    )
    x = torch.gather(x, 1, perm[..., None, None, None].expand_as(x))
    x = x.view(B, grid, grid, C, p, p).permute(0, 3, 1, 4, 2, 5).contiguous()
    out = x.view(B, C, target_h, target_h)
    if target_h != H:
        out = F.interpolate(out, size=H, mode="bilinear", align_corners=False)
    return out


def _memory_nce(self, z_img, z_jig, idx):
    """Eq. 5 of the paper: both views against the image's slot in the memory.

    The positive ``m_I`` and the negatives are equally old, so telling fresh
    from stale features does not help, and ``m_I`` comes from another crop of the
    image. The slots of the global batch move after the loss is computed.
    """
    z_img, z_jig = z_img.float(), z_jig.float()
    with torch.no_grad():
        positive = self.memory.index_select(0, idx)
        # Drawn on the CPU, as the shapes and values are needed only once.
        drawn = torch.randint(len(self.memory), (self.memory_negatives,))
        negatives = self.memory.index_select(0, drawn.to(idx.device))

    def nce(z):
        pos = (z * positive).sum(dim=-1, keepdim=True)
        logits = torch.cat([pos, z @ negatives.T], dim=1) / self.temperature
        target = torch.zeros(len(z), dtype=torch.long, device=z.device)
        return F.cross_entropy(logits, target)

    loss = self.lambda_pirl * nce(z_jig) + (1 - self.lambda_pirl) * nce(z_img)
    with torch.no_grad():
        slots = torch.cat(all_gather(idx))
        fresh = torch.cat(all_gather(z_img.detach().contiguous()))
        momentum = self.memory_momentum
        moved = momentum * self.memory.index_select(0, slots) + (1 - momentum) * fresh
        self.memory.index_copy_(0, slots, F.normalize(moved, dim=-1))
    return loss


def pirl(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for PIRL (Pretext-Invariant Representation Learning).

    PIRL trains the encoder so that an image and its jigsaw-shuffled version
    share a representation. The jigsaw is built here from the image itself
    (PIRL is single-augmentation); the image's projection is pushed into a
    memory bank and the jigsaw's projection is matched against it.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: Feature extraction network
            - proj_image: Projection head for the images
            - proj_jigsaw: Projection head for the jigsaws
            - queue: :class:`~stable_pretraining.callbacks.queues.UnsortedQueue`
              memory bank of earlier image projections
            - temperature: NCE temperature
            - lambda_pirl: Weight of the (jigsaw, image) term against the
              (image, image) term
            - jigsaw_grid: Grid size of the jigsaw
            - memory (optional): ``[N, D]`` buffer with one slot per training
              image, the paper's memory bank. Replaces ``queue`` and needs
              ``"sample_idx"`` in the batch, plus the attributes
              ``memory_negatives`` and ``memory_momentum``
        batch: A dict with ``"image"`` [B, C, H, W] (square images). A
            multi-view batch (from MultiViewTransform) is accepted too: its
            first view is used and the other views are ignored.
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:

            - 'embedding': Backbone features of the images [B, D]
            - 'loss': ``lambda_pirl * NCE(jigsaw, image) +
              (1 - lambda_pirl) * NCE(image, image)`` against the memory bank
              (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the PIRL paper :cite:`misra2020self`. The memory bank is
        a FIFO queue of image projections that includes the current batch, so
        each image also meets its own key among the negatives. It is kept
        per GPU (not gathered across DDP ranks). There, positives are always
        newer than the negatives and training can collapse; with ``memory``
        both come from the bank, as in the paper.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.callbacks.queues import UnsortedQueue
            from stable_pretraining.forward import pirl

            module = spt.Module(
                forward=pirl,
                backbone=spt.backbone.from_torchvision("resnet50"),
                proj_image=torch.nn.Linear(2048, 128, bias=False),
                proj_jigsaw=torch.nn.Linear(2048, 128, bias=False),
                queue=UnsortedQueue(max_length=16384, shape=(128,)),
                temperature=0.07,
                lambda_pirl=0.5,
                jigsaw_grid=4,
            )
    """
    views = _get_views_list(batch)
    view = batch if views is None else views[0]
    images = view["image"]
    out = {}
    if "label" in view:
        out["label"] = view["label"]

    if not self.training:
        out["embedding"] = self.backbone(images)
        return out

    jigsaw = _shuffle_patches(images, grid=self.jigsaw_grid)

    h_img, h_jig = _embed_views(self.backbone, [images, jigsaw])
    out["embedding"] = h_img
    z_img = F.normalize(self.proj_image(h_img), dim=-1)
    z_jig = F.normalize(self.proj_jigsaw(h_jig), dim=-1)

    if getattr(self, "memory", None) is not None:
        if "sample_idx" not in view:
            raise ValueError("PIRL's memory bank needs 'sample_idx' in the batch")
        out["loss"] = _memory_nce(self, z_img, z_jig, view["sample_idx"])
        self.log(
            f"{stage}/loss", out["loss"], on_step=True, on_epoch=True, sync_dist=True
        )
        return out

    with torch.no_grad():
        queue_keys = self.queue.append(z_img.detach().to(torch.float32)).to(z_img.dtype)

    # NCE 1: jigsaw vs (positive=image, negatives=queue)
    pos1 = (z_jig * z_img.detach()).sum(dim=-1, keepdim=True)
    neg1 = z_jig @ queue_keys.T
    logits1 = torch.cat([pos1, neg1], dim=1) / self.temperature
    tgt = torch.zeros(z_jig.shape[0], dtype=torch.long, device=z_jig.device)
    loss1 = F.cross_entropy(logits1, tgt)

    # NCE 2: image vs (positive=image-itself in queue, negatives=other queue)
    pos2 = (z_img * z_img.detach()).sum(dim=-1, keepdim=True)
    neg2 = z_img @ queue_keys.T
    logits2 = torch.cat([pos2, neg2], dim=1) / self.temperature
    loss2 = F.cross_entropy(logits2, tgt)

    out["loss"] = self.lambda_pirl * loss1 + (1 - self.lambda_pirl) * loss2
    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
    )
    return out
