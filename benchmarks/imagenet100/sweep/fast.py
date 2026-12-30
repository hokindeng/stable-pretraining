"""Remove steps in which the host waits for the chip. None of them changes a result.

An accelerator works through a queue that the host fills. Reading a value back, or an
operation that only exists on the CPU, empties the queue: the chip then idles while the
host prepares the next operations. On Neuron these waits took a third of a step.
"""

import functools

import torch
import torch.nn.functional as F

_interpolate = F.interpolate


@functools.lru_cache(maxsize=None)
def _resize_matrix(old, new, mode, align_corners, antialias, device):
    """``[new, old]`` weights of a one-dimensional resize, read off the identity."""
    basis = torch.eye(old).view(1, old, old, 1)
    weights = _interpolate(
        basis, (new, 1), mode=mode, align_corners=align_corners, antialias=antialias
    )
    return weights[0, :, :, 0].T.contiguous().to(device)


def interpolate(
    input,
    size=None,
    scale_factor=None,
    mode="nearest",
    align_corners=None,
    recompute_scale_factor=None,
    antialias=False,
):
    """``F.interpolate`` as two matrix products for bilinear and bicubic to a size."""
    if mode not in ("bilinear", "bicubic") or size is None or input.dim() != 4:
        return _interpolate(
            input,
            size,
            scale_factor,
            mode,
            align_corners,
            recompute_scale_factor,
            antialias,
        )
    size = (size, size) if isinstance(size, int) else tuple(size)
    rows, columns = (
        _resize_matrix(old, new, mode, align_corners, antialias, input.device)
        for old, new in zip(input.shape[-2:], size)
    )
    with torch.autocast(input.device.type, enabled=False):
        return (rows @ input.float() @ columns.T).to(input.dtype)


def remove_waits(module, trainer):
    """Apply to a module and its trainer before ``fit``."""
    F.interpolate = interpolate  # the CPU resizes position embeddings otherwise
    # BatchNorm's int64 step counter goes through the host, once per layer and step.
    # Only a cumulative average (momentum=None) reads it.
    for layer in module.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            if layer.momentum is not None:
                layer.num_batches_tracked = None
    # Lightning broadcasts a SIGTERM flag before every step and reads it back. Runs
    # resume from their last checkpoint instead.
    trainer.fit_loop.epoch_loop._broadcast_sigterm_tensor = lambda: None
    # No logger is attached: the curve comes from our own callback.
    module.log = module.log_dict = lambda *args, **kwargs: None


def quiet_callbacks(trainer):
    """Stop the EMA callback from logging its coefficient; call when training starts."""
    for callback in trainer.callbacks:
        if type(callback).__name__ == "TeacherStudentCallback":
            callback.verbose = False
