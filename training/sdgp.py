"""One two-domain SDGP episode. The optimizer sees only the projected gradient."""

import torch
import torch.distributed as dist
from torch.func import functional_call

EPS = 1e-12


def project(g, h, k):
    """Find the smallest change to g satisfying the adaptive half-space constraint."""
    gg, hh, dot = g.dot(g), h.dot(h), g.dot(h)
    valid = (gg > EPS) & (hh > EPS) & torch.isfinite(torch.stack((gg, hh, dot))).all()
    scale = (gg + EPS).sqrt() * (hh + EPS).sqrt()
    margin = (dot + k * scale).clamp_min(0)
    coefficient = (margin - dot).clamp_min(0) / hh.clamp_min(EPS)

    corrected = torch.where(valid, g + coefficient * h, g)
    conflict = valid & (dot < 0)
    cosine = torch.where(valid, dot / (gg.sqrt() * hh.sqrt()), 0.0)
    return corrected, conflict, cosine, valid


def gradients(loss, params, retain_graph=False):
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    return [torch.zeros_like(p) if grad is None else grad for p, grad in zip(params, grads)]


def virtual_update(model, loss, lr, clip):
    """A first-order SGD step. Only the real forward updates running statistics."""
    params = dict(model.named_parameters())
    grads = gradients(loss, list(params.values()), retain_graph=True)
    norm = torch.stack([grad.norm() for grad in grads]).norm()
    scale = (clip / (norm + 1e-6)).clamp(max=1)
    fast = {name: p - lr * (scale * grad) for (name, p), grad in zip(params.items(), grads)}
    buffers = {name: value.clone() for name, value in model.named_buffers()}
    return fast, buffers


def mean_gradient(grads):
    """Synchronize before projection so all ranks apply the same correction."""
    flat = torch.cat([grad.reshape(-1) for grad in grads])
    if dist.is_initialized():
        dist.all_reduce(flat)
        flat.div_(dist.get_world_size())
    return flat


def episode(model, source, held_out, domain, lr, clip):
    train_loss, _ = model(**source)
    state = virtual_update(model, train_loss, lr, clip)
    test_loss, score = functional_call(model, state, (), {**held_out, "domain": domain})
    h = mean_gradient(gradients(score, list(model.parameters()), retain_graph=True))
    return train_loss + test_loss, test_loss.detach(), score.detach(), h


@torch.no_grad()
def project_gradients(model, h, k):
    # Lightning has already reduced the recognition gradient across ranks.
    params = list(model.parameters())
    g = torch.cat([
        (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
        for p in params
    ])
    corrected, conflict, cosine, valid = project(g, h, k)
    for p, grad in zip(params, corrected.split([p.numel() for p in params])):
        p.grad = grad.view_as(p)
    return torch.stack((conflict, cosine, valid))
