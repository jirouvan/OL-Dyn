"""Local support, tangent-plane rotation and source-balanced normal attention.

The checkpoint keys M2, M3 and M5 denote LSG, TPR and SBA, respectively.
All inputs to these modules come from observations or predictions. Reference
normals and validity masks are used separately in oldyn.training.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.GroupNorm(8, cout),
        nn.GELU(),
    )


def zero(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def rays_from_K(K, h, w, *, dtype=None):
    """Return unnormalized axial rays [B, 3, H, W] for intrinsics [B, 3, 3]."""
    yy, xx = torch.meshgrid(
        torch.arange(h, device=K.device), torch.arange(w, device=K.device), indexing="ij"
    )
    uv = torch.stack((xx, yy, torch.ones_like(xx)), 0).to(dtype or K.dtype)
    return torch.einsum("bij,jhw->bihw", torch.linalg.inv(K.to(uv.dtype)), uv)


class _ExtremeEigenvector(torch.autograd.Function):
    """Differentiate the selected axis using only its two eigenvalue gaps."""

    @staticmethod
    def forward(ctx, matrix, largest):
        values, vectors = torch.linalg.eigh(matrix)
        ctx.save_for_backward(values, vectors)
        ctx.index = 2 if largest else 0
        return vectors[..., ctx.index]

    @staticmethod
    def backward(ctx, grad):
        values, vectors = ctx.saved_tensors
        k = ctx.index
        n = vectors[..., k]
        others = [i for i in range(3) if i != k]
        v = vectors[..., others]
        gaps = values[..., k, None] - values[..., others]
        signs = torch.where(gaps >= 0, 1.0, -1.0)
        gaps = signs * gaps.abs().clamp_min(1e-9)
        coef = torch.einsum("...ij,...i->...j", v, grad) / gaps
        tangent = torch.einsum("...ij,...j->...i", v, coef)
        out = tangent[..., :, None] * n[..., None, :]
        return (out + out.transpose(-1, -2)) * 0.5, None


def extreme_eigenvector(matrix, *, largest=False):
    """Select the smallest or largest eigenvector of symmetric 3 by 3 matrices."""
    return _ExtremeEigenvector.apply(matrix, largest)


class SupportKernel(nn.Module):
    """LSG, equations (4) and (5). Inputs are flat arrays over directed edges."""

    mechanism = "density_balanced_metric_support_graph"
    use_context = True
    use_density_divisor = True

    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(10, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU()
        )
        self.message = nn.Sequential(nn.Linear(128, 64), nn.GELU(), zero(nn.Linear(64, 1)))

    def forward(self, edges, query_index, query_count, base_weights, density, *, enabled=True):
        """Return one weight per edge, normalized within each query neighborhood."""
        if not enabled:
            return base_weights
        h = self.embed(edges)
        counts = torch.bincount(query_index, minlength=query_count).to(h).clamp_min(1)
        if self.use_context:
            context = h.new_zeros(query_count, h.shape[-1]).index_add(0, query_index, h)
            context = (context / counts[:, None])[query_index]
        else:
            context = torch.zeros_like(h)
        raw = self.message(torch.cat((h, context), -1)).squeeze(-1).clamp(-6, 6)
        weight = base_weights.clamp_min(1e-6) * raw.exp()
        if self.use_density_divisor:
            weight = weight / density.clamp_min(1)
        totals = weight.new_zeros(query_count).index_add(0, query_index, weight)
        weight = weight / totals[query_index].clamp_min(1e-12)

        # Mixing with a uniform distribution reduces the squared mass S to
        # 1/n + (1-beta)^2 * (S - 1/n). Keep six effective samples if possible.
        uniform = 1 / counts[query_index]
        square_sum = weight.new_zeros(query_count).index_add(0, query_index, weight.square())
        target = torch.minimum(counts, counts.new_tensor(6))
        ratio = ((1 / target - 1 / counts) / (square_sum - 1 / counts).clamp_min(1e-12)).clamp(0, 1)
        beta = (1 - ratio.sqrt()).detach()
        return (1 - beta[query_index]) * weight + beta[query_index] * uniform


class SupportNoDensity(SupportKernel):
    """Remove the explicit divisor, retaining density in the input features."""

    use_density_divisor = False


class SupportNoContext(SupportKernel):
    """Zero the neighborhood embedding while retaining the density divisor."""

    use_context = False


def weighted_planes(points, weights, query_index, query_count):
    """Fit weighted TLS planes to preselected same-surface neighborhoods.

    Each row of points [E, 3] belongs to query_index[e]. The three outputs
    are unit normals [Q, 3], fit validity [Q] and RMS residuals in meters [Q].
    Discard the normals and residuals of invalid fits.
    """
    p, w = points.double(), weights.double()
    totals = w.new_zeros(query_count).index_add(0, query_index, w).clamp_min(1e-12)
    mean = p.new_zeros(query_count, 3).index_add(0, query_index, p * w[:, None]) / totals[:, None]
    delta = p - mean[query_index]
    products = (delta[..., :, None] * delta[..., None, :]) * w[:, None, None]
    cov = p.new_zeros(query_count, 3, 3).index_add(0, query_index, products) / totals[:, None, None]
    values = torch.linalg.eigvalsh(cov.detach())
    count = torch.bincount(query_index, minlength=query_count)
    valid = (
        (count >= 6)
        & (values[:, 1] > 1e-12)
        & (values[:, 1] > values[:, 2] * 1e-8)
        & ((values[:, 1] - values[:, 0]) / values[:, 1].clamp_min(1e-12) >= 0.05)
    )
    normals = extreme_eigenvector(cov).float()
    signs = torch.gather(normals, 1, normals.abs().argmax(1, keepdim=True)).sign()
    normals = normals * torch.where(signs == 0, 1.0, signs)
    residual = values[:, 0].clamp_min(0).sqrt().float()
    return normals, valid, residual


def tangent_retraction(normals, delta2):
    """Rotate unit normals [B, 3, H, W] using tangent coordinates [B, 2, H, W]."""
    axis_id = normals.detach().abs().argmin(1)
    axis = F.one_hot(axis_id, 3).permute(0, 3, 1, 2).to(normals)
    b1 = F.normalize(torch.cross(normals, axis, dim=1), dim=1)
    b2 = torch.cross(normals, b1, dim=1)
    delta = b1 * delta2[:, :1] + b2 * delta2[:, 1:]
    # Avoid a singular derivative of sqrt at the zero-initialized correction.
    radius = delta.square().sum(1, keepdim=True).clamp_min(1e-12).sqrt()
    result = normals * torch.cos(radius) + delta * torch.sinc(radius / math.pi)
    return F.normalize(result, dim=1)


class TangentHead(nn.Module):
    """TPR, equations (6) and (7), conditioned on frozen MiT image features."""

    mechanism = "feature_conditioned_tangent_rotation_head"
    channels = (64, 128, 320, 512)

    def __init__(self):
        super().__init__()
        self.projects = nn.ModuleList([nn.Conv2d(c, 24, 1) for c in self.channels])
        self.decode = nn.Sequential(block(96 + 8, 96), block(96, 64), zero(nn.Conv2d(64, 2, 1)))

    def forward(self, features, normals, rays, residual, valid, *, enabled=True):
        """Use channel-first feature maps, normals, rays, residuals and a BHW mask."""
        if not enabled:
            return normals
        hw = features[0].shape[-2:]
        rgb = [
            F.interpolate(p(f), size=hw, mode="bilinear", align_corners=False)
            for p, f in zip(self.projects, features, strict=True)
        ]
        extra = torch.cat((normals, F.normalize(rays, dim=1), residual, valid[:, None].to(normals)), 1)
        extra = F.interpolate(extra, size=hw, mode="bilinear", align_corners=False)
        delta = self.decode(torch.cat((*rgb, extra), 1))
        delta = F.interpolate(delta, size=normals.shape[-2:], mode="bilinear", align_corners=False)
        delta = (math.pi / 2) * torch.tanh(delta / (math.pi / 2))
        return tangent_retraction(normals, delta)


class TangentNoRGB(TangentHead):
    """Zero the four image feature maps before projection."""

    def forward(self, features, *args, **kwargs):
        return super().forward(tuple(torch.zeros_like(v) for v in features), *args, **kwargs)


def scatter_to_matrix(scatter):
    """Expand [xx, yy, zz, xy, xz, yz] into a symmetric 3 by 3 matrix."""
    xx, yy, zz, xy, xz, yz = scatter.unbind(-1)
    return torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz), -1).reshape(*xx.shape, 3, 3)


class _SourceFusion(nn.Module):
    mechanism = "source_balanced_projective_normal_attention"

    def forward(self, scatter, quality, valid, *, original=None, enabled=True):
        """Fuse scatter [B,Q,K,6] with quality [B,Q,K,4] and validity [B,Q,K].

        Only queries with at least one visible source have a meaningful output.
        Callers filter the result with valid.any(-1).
        """
        if not enabled:
            if original is None:
                raise ValueError("Disabling fusion requires the original normal")
            return original
        if not 1 <= scatter.shape[-2] <= 4:
            raise ValueError("Expected one to four source frames")
        alpha = self.weights(scatter, quality, valid)
        matrix = scatter_to_matrix((alpha[..., None] * scatter).sum(-2))
        return extreme_eigenvector(matrix.double(), largest=True).float()


class SourceAttention(_SourceFusion):
    """SBA, equations (8) and (9). Each frame contributes a mean scatter matrix."""

    use_context = True

    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(10, 48), nn.GELU(), nn.Linear(48, 48), nn.GELU()
        )
        self.out = nn.Sequential(nn.Linear(96, 48), nn.GELU(), zero(nn.Linear(48, 1)))

    def weights(self, scatter, quality, valid):
        h = self.embed(torch.cat((scatter, quality), -1))
        if self.use_context:
            count = valid.sum(-1, keepdim=True).clamp_min(1)[..., None]
            context = ((h * valid[..., None]).sum(-2, keepdim=True) / count).expand_as(h)
        else:
            context = torch.zeros_like(h)
        logits = self.out(torch.cat((h, context), -1)).squeeze(-1)
        logits = logits.masked_fill(~valid, -1e4)
        alpha = torch.softmax(logits, -1) * valid
        return alpha / alpha.sum(-1, keepdim=True).clamp_min(1e-8)


class SourceNoContext(SourceAttention):
    """Score each frame without the mean embedding across frames."""

    use_context = False


class EqualSourceAttention(_SourceFusion):
    """Inference control using equal weights over all visible frames."""

    def weights(self, scatter, quality, valid):
        return valid.to(scatter) / valid.sum(-1, keepdim=True).clamp_min(1)


HEADS = {"M2": SupportKernel, "M3": TangentHead, "M5": SourceAttention}
VARIANTS = {
    "M2:no_density": SupportNoDensity,
    "M2:no_context": SupportNoContext,
    "M3:no_rgb": TangentNoRGB,
    "M5:no_context": SourceNoContext,
    "M5:equal_attention": EqualSourceAttention,
}


class NetworkBundle(nn.Module):
    """Construct any subset of the three heads, including the empty baseline.

    Use variants={"M2": "no_density"} for the explicit divisor ablation.
    Full checkpoints use parts.M2.*, parts.M3.* and parts.M5.* tensor names.
    """

    def __init__(self, modules, variants=None):
        super().__init__()
        self.modules_used = tuple(sorted(modules))
        self.variants = dict(variants or {})
        self.parts = nn.ModuleDict()
        if not set(self.modules_used) <= HEADS.keys():
            raise ValueError("Use M2 (LSG), M3 (TPR) or M5 (SBA)")
        if len(set(self.modules_used)) != len(self.modules_used):
            raise ValueError("Duplicate head")
        if not self.variants.keys() <= set(self.modules_used):
            raise ValueError("A variant must refer to an active head")
        for name in self.modules_used:
            variant = self.variants.get(name, "full")
            key = f"{name}:{variant}"
            if variant != "full" and key not in VARIANTS:
                raise ValueError(f"Unknown variant {key}")
            # Reproduce the independent CPU initialization of each head without
            # changing the caller's random stream or touching a CUDA generator.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(17)
                self.parts[name] = VARIANTS.get(key, HEADS[name])()
        self.mechanism = "+".join(self.parts[n].mechanism for n in self.modules_used)

    def part(self, name):
        return self.parts[name]

    def load_part(self, name, state):
        """Load an individual head from a plain or bundle state dict, strictly."""
        prefix = f"parts.{name}."
        if any(k.startswith("parts.") for k in state):
            state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        return self.part(name).load_state_dict(state, strict=True)
