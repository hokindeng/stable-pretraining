"""Spend less time on the host: fewer waits for the chip, cheaper image transforms.

An accelerator works through a queue that the host fills. Reading a value back, or an
operation that only exists on the CPU, empties the queue: the chip then idles while the
host prepares the next operations. On Neuron these waits took a third of a step.
"""

import functools
import importlib

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2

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


def _shift_hue(image, factor):
    pixels = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2HSV_FULL)
    pixels[..., 0] += np.uint8(int(factor * 255) % 256)  # wraps around, as hue does
    return Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_HSV2RGB_FULL))


def _blur(image, sigma):
    sigma = float(sigma)
    return Image.fromarray(cv2.GaussianBlur(np.asarray(image), (0, 0), sigma))


def use_opencv():
    """Let OpenCV shift the hue and blur: half the loading time of a view with PIL.

    Random numbers are drawn as before. Pixels differ from PIL's by under 1/255 on
    average, because the two round differently.
    """
    from stable_pretraining.data import transforms as T

    cv2.setNumThreads(0)  # the loader's workers are the parallelism
    call_kernel = v2.ColorJitter._call_kernel

    def jitter_kernel(self, functional, image, *args, **kwargs):
        if functional is v2.functional.adjust_hue and isinstance(image, Image.Image):
            return _shift_hue(image, kwargs["hue_factor"])
        return call_kernel(self, functional, image, *args, **kwargs)

    T.ColorJitter._call_kernel = jitter_kernel
    blur = T.PILGaussianBlur._pixels
    T.PILGaussianBlur._pixels = staticmethod(
        lambda image, sigma: (
            _blur(image, sigma)
            if isinstance(image, Image.Image)
            else blur(image, sigma)
        )
    )


#: Masking modules, and whether the size of their masks varies.
MASKINGS = {"PatchMasking": False, "IJEPAMasking": True, "MultiBlockMasking": True}

#: Block masks keep a multiple of this many patches: a chip compiles once per shape.
MASK_STEP = 8


def _draw(masking, forward, batch, patches, grid_h, grid_w):
    """Draw masks on the CPU, block masks again until their size is a multiple."""
    dummy = torch.zeros(batch, patches, 1)
    for _ in range(1000):
        out = forward(masking, dummy, grid_h, grid_w)
        blocks = out["target_idx"] if "target_idx" in out else out["ids_keep"]
        if blocks.shape[1] % MASK_STEP == 0 and blocks.shape[1] > 0:
            break
    if "context_idx" in out and out["context_idx"].shape[1] > MASK_STEP:
        # the context is a random subset already: drop up to seven more at random
        context = out["context_idx"]
        size = context.shape[1] // MASK_STEP * MASK_STEP
        kept = torch.randperm(context.shape[1])[:size].sort().values
        out["context_idx"] = context[:, kept]
    return out


def salt_masks(generate):
    """The same limit on the mask sizes for SALT, which draws its own block masks."""

    @functools.wraps(generate)
    def wrapped(self, grid_h, grid_w, device):
        for _ in range(1000):
            context, target = generate(self, grid_h, grid_w, torch.device("cpu"))
            if len(target) % MASK_STEP == 0 and len(context) >= MASK_STEP:
                break
        size = max(1, len(context) // MASK_STEP) * MASK_STEP
        context = context[torch.randperm(len(context))[:size].sort().values]
        return context.to(device), target.to(device)

    return wrapped


def sample_on_cpu(forward, multiple):
    """Let a masking module draw its masks on the CPU and copy the result.

    The samplers read values back and handle images one by one. ``multiple`` limits
    the number of patches to multiples of :data:`MASK_STEP`.
    """

    @functools.wraps(forward)
    def wrapped(self, x, grid_h, grid_w):
        if not self.training or x.dim() != 3:
            return forward(self, x, grid_h, grid_w)
        if multiple:
            out = _draw(self, forward, *x.shape[:2], grid_h, grid_w)
        else:
            out = forward(self, torch.zeros(*x.shape[:2], 1), grid_h, grid_w)
        fields = {
            k: [m.to(x.device) for m in v] if isinstance(v, list) else v.to(x.device)
            for k, v in out.items()
        }
        if "visible" in fields:
            keep = fields["ids_keep"].unsqueeze(-1).expand(-1, -1, x.shape[2])
            fields["visible"] = torch.gather(x, 1, keep)
        return type(out)(**fields)

    return wrapped


def _recent(queue):
    """Contents of a queue; while it fills, the latest 2^k entries only.

    A queue that grows with every batch has a new shape, to be compiled, per step.
    """
    state = queue._read_state()
    if state["filled"]:
        return queue.out
    end = state["pointer"]
    return queue.out[end - (1 << end.bit_length() >> 1) : end]


_attention = F.scaled_dot_product_attention

#: Largest attention of one call, images x queries x keys: 128 images at 224 px.
#: On Trn2, 256 images take 170 ms instead of 2 x 3 ms.
ATTENTION_LIMIT = 128 * 200 * 200


def attention(query, key, value, attn_mask=None, *args, **kwargs):
    """``F.scaled_dot_product_attention`` in parts when the batch is too large."""
    images = len(query)
    size = images * query.shape[-2] * key.shape[-2]
    if attn_mask is not None or size <= ATTENTION_LIMIT or images % 2:
        return _attention(query, key, value, attn_mask, *args, **kwargs)
    halves = zip(query.chunk(2), key.chunk(2), value.chunk(2))
    return torch.cat([attention(q, k, v, None, *args, **kwargs) for q, k, v in halves])


_max_pool2d = F.max_pool2d


def max_pool2d(x, kernel_size, stride=None, padding=0, dilation=1, *args, **kwargs):
    """``F.max_pool2d`` from slices and maxima: Trainium runs the original on the CPU."""
    size = [kernel_size] * 2 if isinstance(kernel_size, int) else list(kernel_size)
    step = stride or size
    step = [step] * 2 if isinstance(step, int) else list(step)
    pad = [padding] * 2 if isinstance(padding, int) else list(padding)
    if dilation not in (1, (1, 1)) or any(args) or any(kwargs.values()):
        return _max_pool2d(x, kernel_size, stride, padding, dilation, *args, **kwargs)
    if any(pad):
        x = F.pad(x, (pad[1], pad[1], pad[0], pad[0]), value=float("-inf"))
    for dim, k, s in ((-2, size[0], step[0]), (-1, size[1], step[1])):
        out = (x.shape[dim] - k) // s + 1
        if k == s:
            x = x.narrow(dim, 0, out * k).unflatten(dim, (out, k)).amax(dim)
        else:
            parts = [slice(i, i + (out - 1) * s + 1, s) for i in range(k)]
            parts = [x[..., p, :] if dim == -2 else x[..., p] for p in parts]
            x = functools.reduce(torch.maximum, parts)
    return x


_randperm = torch.randperm


def _randperm_on_cpu(*args, device=None, **kwargs):
    """Draw on the CPU: the device sorts random numbers, and the host waits for it."""
    order = _randperm(*args, **kwargs)
    return order if device is None else order.to(device, non_blocking=True)


def _rotate(x, coords, freqs):
    from stable_pretraining.backbone.capi import rotate_half

    angle = coords @ freqs
    return x * angle.cos() + rotate_half(x) * angle.sin()


@functools.lru_cache(maxsize=None)
def _compiled_rotate():
    # One program per shape: the backend does not take shapes with symbols.
    torch._dynamo.config.recompile_limit = 64
    return torch.compile(_rotate, backend="neuron", dynamic=False)


def rotary(self, x, coords):
    """CAPI's rotary embedding as one compiled operation on Neuron.

    One at a time, its small operations took 40% of a training step.
    """
    rotate = _compiled_rotate() if x.device.type == "neuron" else _rotate
    return rotate(x, coords, self.freqs)


def remove_waits(module, trainer):
    """Apply to a module and its trainer before ``fit``."""
    from stable_pretraining.backbone import patch_masking
    from stable_pretraining.callbacks.queues import OrderedQueue, UnsortedQueue

    for name, multiple in MASKINGS.items():
        cls = getattr(patch_masking, name)
        if not hasattr(cls.forward, "__wrapped__"):
            cls.forward = sample_on_cpu(cls.forward, multiple)
    # The methods use a queue as a set, so its order, a sort per step, is not needed.
    UnsortedQueue.get = OrderedQueue.get = _recent
    torch.randperm = _randperm_on_cpu
    # DDP copies rank 0's buffers to the other ranks before each forward, which also
    # makes every counter below stale. Rank 0, which evaluates, is not affected.
    # TiCo's covariance is the one training state that no method code synchronizes.
    if type(module).__name__ != "TiCO" and hasattr(trainer.strategy, "_ddp_kwargs"):
        trainer.strategy._ddp_kwargs["broadcast_buffers"] = False
    if type(module).__name__ == "CAPI":
        from stable_pretraining.backbone.capi import Rope

        Rope.forward = rotary
    if type(module).__name__ == "SALT":
        salt = importlib.import_module("stable_pretraining.methods.salt.forward")
        if not hasattr(salt._generate_masks, "__wrapped__"):
            salt._generate_masks = salt_masks(salt._generate_masks)
    F.scaled_dot_product_attention = attention
    F.max_pool2d = max_pool2d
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


def when_training_starts(module, trainer):
    """The part that has to wait until DDP has wrapped the module."""
    for callback in trainer.callbacks:  # logs the EMA coefficient every step
        if type(callback).__name__ == "TeacherStudentCallback":
            callback.verbose = False
    # Queue positions and EMA coefficients are plain numbers to the host.
    for layer in module.modules():
        for name in getattr(layer, "_state_names", ()):
            layer._buffers[name] = layer._buffers[name].cpu()
