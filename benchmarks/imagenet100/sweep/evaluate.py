"""One evaluation for every method: frozen features, k-NN and a linear classifier.

Features come from a clean center crop through the encoder that the method itself
evaluates (``stage="validate"``). Two are kept: ``embedding``, the vector the method
returns, and ``patches``, the mean of the final patch tokens. Each is scored on its
own. Nothing here touches the training graph, so methods whose online ``embedding``
differs between training and evaluation are compared on the same footing.

Hyperparameters of the classifier, and the choice between the two features, are made
on images held out of the training split. Validation accuracy is only reported.
"""

import torch
import torch.nn.functional as F

from data import NUM_CLASSES, to_device

WEIGHT_DECAYS = (1e-6, 1e-5, 1e-4, 1e-3)


class _PatchTokens:
    """Record the output of the last ViT final norm that runs in a forward pass."""

    def __init__(self, module):
        self.value, self.handles = None, []
        for parent in module.modules():
            norm = getattr(parent, "norm", None)
            if hasattr(parent, "blocks") and isinstance(norm, torch.nn.Module):
                prefix = getattr(parent, "num_prefix_tokens", 0)
                self.handles.append(norm.register_forward_hook(self._hook(prefix)))

    def _hook(self, prefix):
        def hook(module, args, output):
            if isinstance(output, torch.Tensor) and output.ndim == 3:
                self.value = output[:, prefix:].mean(dim=1)

        return hook

    def remove(self):
        for handle in self.handles:
            handle.remove()


@torch.no_grad()
def extract(module, loader, device, autocast=None):
    """Return ``({"embedding": [N, D], "patches": [N, D]}, labels)`` on CPU.

    The last batch is padded to full size, so an accelerator that compiles per shape
    sees one shape only.
    """
    was_training = module.training
    module.eval()
    tokens = _PatchTokens(module)
    # Some forward functions log in evaluation too, which Lightning rejects here.
    saved = {k: module.__dict__.get(k) for k in ("log", "log_dict")}
    module.log = module.log_dict = lambda *args, **kwargs: None
    features, labels = {"embedding": [], "patches": []}, []
    try:
        for batch in loader:
            views = batch["views"] if "views" in batch else [batch]
            label = views[0]["label"]
            n, pad = len(label), loader.batch_size - len(label)
            views = [
                {"image": to_device(F.pad(v["image"], (0, 0) * 3 + (0, pad)), device)}
                for v in views
            ]
            inputs = {"views": views} if "views" in batch else views[0]
            tokens.value = None
            with autocast() if autocast else torch.autocast("cpu", enabled=False):
                out = type(module).forward_fn(module, inputs, "validate")
            features["embedding"].append(out["embedding"].float().cpu()[:n])
            if tokens.value is not None and len(tokens.value) == loader.batch_size:
                features["patches"].append(tokens.value.float().cpu()[:n])
            labels.append(label)
    finally:
        tokens.remove()
        for name, value in saved.items():
            if value is None:
                delattr(module, name)
            else:
                setattr(module, name, value)
        module.train(was_training)
    return {k: torch.cat(v) for k, v in features.items() if v}, torch.cat(labels)


def knn(train_x, train_y, test_x, test_y, k=20, temperature=0.07):
    """Top-1 accuracy in percent of the weighted k-NN classifier."""
    train_x, test_x = F.normalize(train_x, dim=1), F.normalize(test_x, dim=1)
    correct = 0
    for x, y in zip(test_x.split(1024), test_y.split(1024)):
        similarity, index = (x @ train_x.T).topk(min(k, len(train_x)), dim=1)
        votes = torch.zeros(len(x), NUM_CLASSES).scatter_add_(
            1, train_y[index], (similarity / temperature).exp()
        )
        correct += (votes.argmax(1) == y).sum().item()
    return 100 * correct / len(test_y)


def fit_linear(x, y, weight_decay, max_iter=100):
    """Multinomial logistic regression by L-BFGS; returns ``(weight, bias)``."""
    weight = torch.zeros(x.shape[1], NUM_CLASSES, requires_grad=True)
    bias = torch.zeros(NUM_CLASSES, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weight, bias], max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(x @ weight + bias, y)
        loss = loss + weight_decay * weight.square().sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    return weight.detach(), bias.detach()


def _accuracy(x, y, classifier):
    logits = x @ classifier[0] + classifier[1]
    top5 = logits.topk(5, dim=1).indices.eq(y[:, None])
    return 100 * top5[:, 0].float().mean().item(), 100 * top5.any(
        1
    ).float().mean().item()


def score(train, test, dev_fraction=0.1, tune=True):
    """Score every feature; return a flat dict of accuracies in percent.

    Args:
        train: ``(features, labels)`` from :func:`extract` on training images.
        test: The same on the validation split.
        dev_fraction: Share of ``train`` used to choose the weight decay.
        tune: Try all of ``WEIGHT_DECAYS``, else use 1e-5.
    """
    (train_x, train_y), (test_x, test_y) = train, test
    order = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(0))
    n_dev = int(len(order) * dev_fraction)
    dev, fit = order[:n_dev], order[n_dev:]
    out, best = {}, None
    for name in train_x:
        x, xt = train_x[name], test_x[name]
        if not (torch.isfinite(x).all() and torch.isfinite(xt).all()):
            out[f"{name}/finite"] = False
            continue
        out[f"{name}/knn"] = knn(x, train_y, xt, test_y)
        mean, std = x[fit].mean(0), x[fit].std(0) + 1e-6
        x, xt = (x - mean) / std, (xt - mean) / std
        trials = []
        for decay in WEIGHT_DECAYS if tune else (1e-5,):
            classifier = fit_linear(x[fit], train_y[fit], decay)
            trials.append((_accuracy(x[dev], train_y[dev], classifier)[0], decay))
        dev_top1, decay = max(trials)
        classifier = fit_linear(x, train_y, decay)
        top1, top5 = _accuracy(xt, test_y, classifier)
        out.update(
            {
                f"{name}/dev_top1": dev_top1,
                f"{name}/top1": top1,
                f"{name}/top5": top5,
                f"{name}/weight_decay": decay,
            }
        )
        if best is None or dev_top1 > best[0]:
            best = (dev_top1, name)
    if best:
        name = best[1]
        out.update(
            feature=name,
            top1=out[f"{name}/top1"],
            top5=out[f"{name}/top5"],
            knn=out[f"{name}/knn"],
        )
    return out
