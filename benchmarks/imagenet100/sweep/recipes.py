"""One recipe per method for the ImageNet-100 sweep.

Every method that trains on images alone is listed here with the same defaults:
ViT-S/16 at 224 px, batch 256, AdamW, 10 warmup epochs and cosine decay. An entry
only says what differs. Hyperparameters come from ``benchmarks/imagenet10`` where a
ViT-S recipe exists, and from the method class's defaults otherwise.

``note`` is printed next to the result: it marks every row that is not comparable
like for like with the others.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

VIT = "vit_small_patch16_224"

#: In the library, but trained on more than images (text, video, series, points...).
NOT_IMAGE_ONLY = (
    "COSTAR",
    "FLIP",
    "LeHami",
    "LeVLJEPA",
    "LeWM",
    "PointJEPA",
    "RCaux",
    "SigLIP",
    "SubJEPA",
    "TS2Vec",
)


@dataclass(frozen=True)
class Recipe:
    """How to train one method.

    Args:
        views: Input layout, one of the keys of ``data.TRAIN_TRANSFORMS``.
        kwargs: Arguments of the method class.
        lr: Peak learning rate at batch 256.
        weight_decay: Weight decay.
        betas: AdamW betas.
        encoder_arg: Name of the argument that takes the backbone, or ``None``.
        backbone: timm name given to ``encoder_arg``.
        own_optim: Keep the optimizer that the method class sets itself.
        needs: Method whose finished encoder this one starts from.
        unused_parameters: Some parameters get no gradient, which plain DDP rejects.
        note: Caveat to print with the result.
    """

    views: str = "two"
    kwargs: dict[str, Any] = field(default_factory=dict)
    lr: float = 5e-4
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    encoder_arg: Optional[str] = "encoder_name"
    backbone: str = VIT
    own_optim: bool = False
    needs: Optional[str] = None
    unused_parameters: bool = False
    note: str = ""


# Prototypes of unit length, as in the official code, and a teacher temperature that
# stays at 0.04. Without the first, DINOv2's CLS loss stayed at ln(8192) for 30 epochs.
# With a warmup to 0.07, DINOv3's collapsed to it after epoch 40: against the student's
# 0.1 the targets are too flat while the views of an image still disagree.
# The official masks: blocks, on half of the images. With a random 30% of every image,
# DINOv2 lost accuracy from epoch 110 on and DINOv3 from epoch 70 on.
_DINO_HEADS = dict(
    n_cls_prototypes=8192,
    n_patch_prototypes=2048,
    unit_prototypes=True,
    temperature_teacher=0.04,
    warmup_epochs_temperature_teacher=0,
    mask_ratio_min_max=(0.1, 0.5),
)

RECIPES: dict[str, Recipe] = {
    # --- two augmented views -------------------------------------------------
    "ADNCE": Recipe(),
    "AlignUniform": Recipe(),
    "All4One": Recipe(),
    "BarlowTwins": Recipe(kwargs=dict(projector_dims=(2048, 2048, 2048))),
    "BayesNCL": Recipe(),
    "BYOL": Recipe(),
    "CMAE": Recipe(lr=1.5e-4),
    "CorInfoMax": Recipe(),
    "CPLearn": Recipe(),
    "DCL": Recipe(),
    "DenseCL": Recipe(kwargs=dict(queue_length=8192)),
    "DirectCLR": Recipe(
        kwargs=dict(subspace_dim=128), note="subspace 128 of 384 dimensions"
    ),
    "DirectPred": Recipe(),
    "FlatNCE": Recipe(),
    "FroSSL": Recipe(),
    "HCL": Recipe(),
    "LambdaJEPA": Recipe(),
    "LpJEPA": Recipe(),
    "MEC": Recipe(),
    "MMCR": Recipe(),
    "MoCov2": Recipe(kwargs=dict(queue_length=8192), lr=1.5e-4, weight_decay=0.1),
    "MoCov3": Recipe(lr=1.5e-4, weight_decay=0.1),
    "MSF": Recipe(kwargs=dict(queue_length=8192)),
    "MSN": Recipe(),
    "NNCLR": Recipe(kwargs=dict(queue_length=8192), lr=1e-3),
    "PMSN": Recipe(),
    "PIRL": Recipe(kwargs=dict(queue_length=8192, head_norm=True)),
    "PolyView": Recipe(note="2 views, where it equals SimCLR"),
    "ReSA": Recipe(),
    "ReSSL": Recipe(),
    "RINCE": Recipe(),
    "SCE": Recipe(kwargs=dict(queue_length=8192)),
    "SFRIK": Recipe(),
    "SimCLR": Recipe(kwargs=dict(temperature=0.2)),
    "SimCo": Recipe(),
    "SimSiam": Recipe(),
    "SpectralCL": Recipe(),
    "SSLEY": Recipe(),
    # As in the paper: a momentum encoder for the second view. One shared network
    # collapsed after epoch 30. The paper's rho is 8 on a loss half as large.
    "TiCO": Recipe(kwargs=dict(momentum_encoder=True, rho=16.0)),
    "TWIST": Recipe(lr=3e-4, weight_decay=0.06),
    "VIbCReg": Recipe(),
    "VICReg": Recipe(kwargs=dict(projector_dims=(2048, 2048, 2048))),
    "VICRegL": Recipe(),
    "WMSE": Recipe(lr=2e-3, weight_decay=1e-6),
    # --- two views, packed differently ---------------------------------------
    "CMC": Recipe(
        views="lab",
        kwargs=dict(queue_length=0, head_norm=True),
        note="two ViT-S/16, one per color space; in-batch negatives",
    ),
    "EquiMod": Recipe(views="equimod"),
    "IWM": Recipe(
        views="iwm",
        kwargs=dict(predictor_depth=12),
        lr=1e-3,
        weight_decay=0.04,
        unused_parameters=True,
    ),
    "PCL": Recipe(views="pcl"),
    # --- multi-crop ----------------------------------------------------------
    "DINO": Recipe(
        views="crops_2_6",
        kwargs=dict(
            encoder_kwargs={"dynamic_img_size": True},
            warmup_epochs_temperature_teacher=10,
        ),
    ),
    "DINOv2": Recipe(views="crops_2_6", kwargs=_DINO_HEADS),
    "DINOv3": Recipe(views="crops_2_6", kwargs=_DINO_HEADS),
    "iBOT": Recipe(
        views="crops_2_0",
        kwargs=_DINO_HEADS,
    ),
    "SimDINOv2": Recipe(views="crops_2_6", kwargs=dict(ema_decay_start=0.996)),
    "SwAV": Recipe(views="crops_2_4"),
    "LeJEPA": Recipe(views="crops_2_6", lr=4e-4, betas=(0.9, 0.999)),
    "VISReg": Recipe(
        views="crops_2_6",
        kwargs=dict(lamb=0.6, num_projections=1024),
        lr=1e-3,
        betas=(0.9, 0.999),
    ),
    "JEM": Recipe(views="jem", own_optim=True),
    "MIMRefiner": Recipe(
        views="crops_2_0",
        kwargs=_DINO_HEADS,
        encoder_arg=None,
        needs="MAE",
        note="starts from the MAE run",
    ),
    # --- one view ------------------------------------------------------------
    "BEiT": Recipe(views="one", note="random-projection tokenizer, not DALL-E's"),
    "CAPI": Recipe(
        views="one",
        kwargs=dict(
            embed_dim=384, depth=12, num_heads=6, predictor_depth=6, patch_size=16
        ),
        encoder_arg=None,
        own_optim=True,
        note="own ViT-S/16 with 16 registers",
    ),
    "CrossMAE": Recipe(views="one", unused_parameters=True),
    "Data2Vec": Recipe(
        views="one",
        kwargs=dict(top_k_blocks=12, ema_decay_start=0.9998, ema_decay_end=1.0),
        lr=1.5e-3,
        betas=(0.9, 0.98),
    ),
    "DIET": Recipe(views="one_strong"),
    "iGPT": Recipe(views="one", lr=1e-3),
    "IJEPA": Recipe(
        views="one",
        kwargs=dict(predictor_depth=12),
        lr=1e-3,
        weight_decay=0.04,
        encoder_arg="model_or_model_name",
        unused_parameters=True,
    ),
    "LFR": Recipe(
        views="one",
        kwargs=dict(num_projectors=6),  # the paper's choice beyond CIFAR-10
        unused_parameters=True,
        own_optim=True,
        note="6 projectors; trains the encoder in 1 of 6 epochs, as in the paper",
    ),
    "LocalDIM": Recipe(views="one_strong", backbone="resnet18", note="ResNet-18"),
    "MAE": Recipe(
        views="one",
        kwargs=dict(decoder_embed_dim=384, decoder_depth=4, decoder_num_heads=6),
        encoder_arg="model_or_model_name",
    ),
    "MaskFeat": Recipe(views="one", lr=2e-3, betas=(0.9, 0.999)),
    "NEPA": Recipe(
        views="one",
        kwargs=dict(patch_size=16, embed_dim=384, num_heads=6),
        encoder_arg=None,
        note="own ViT-S/16 with RoPE",
    ),
    "RotNet": Recipe(views="one"),
    "SALT": Recipe(
        views="one",
        kwargs=dict(predictor_num_heads=6),
        needs="MAE",
        note="teacher is the MAE run",
    ),
    "SimMIM": Recipe(views="one", lr=1e-3, betas=(0.9, 0.999)),
}
