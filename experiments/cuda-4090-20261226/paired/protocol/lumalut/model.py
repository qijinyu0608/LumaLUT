"""Image-adaptive LUT basis blending and full-resolution trilinear lookup."""
import torch
from torch import nn
from torch.nn import functional as F

THUMB_SIDE = 64
MAP_SIDE = 16
LUMA = (0.2126, 0.7152, 0.0722)
LIFTS = (0.0, 0.9, 2.3, 4.6)


def luminance(image):
    coeff = image.new_tensor(LUMA).view(1, 3, 1, 1)
    return (image * coeff).sum(dim=1, keepdim=True)


def thumbnail(image):
    return F.interpolate(image, size=(THUMB_SIDE, THUMB_SIDE),
                         mode="bilinear", align_corners=False, antialias=True)


def features(thumb):
    y = luminance(thumb)
    dark = (1 - y / .35).clamp(0, 1)
    bright = ((y - .35) / .65).clamp(0, 1)
    return torch.cat([
        thumb.mean((2, 3)), y.mean((2, 3)), y.std((2, 3), correction=0),
        dark.mean((2, 3)), (1 - dark - bright).mean((2, 3)), bright.mean((2, 3)),
    ], dim=1)


def local_map(thumb):
    local = F.avg_pool2d(luminance(thumb), THUMB_SIDE // MAP_SIDE)
    return local


def initial_basis(size, device=None):
    steps = torch.linspace(0, 1, size, device=device)
    b, g, r = torch.meshgrid(steps, steps, steps, indexing="ij")
    rgb = torch.stack((r, g, b))
    y = r * LUMA[0] + g * LUMA[1] + b * LUMA[2]
    return torch.stack([(rgb * ((1 + lift) / (1 + lift * y))).clamp(0, 1) for lift in LIFTS])


def fuse(basis, weights):
    # One small pass over each basis. The 4K frame is sampled only after fusion.
    return (weights @ basis.flatten(1)).reshape(len(weights), *basis.shape[1:])


def heuristic_basis(basis, thumb, spatial):
    y = luminance(thumb).mean((1, 2, 3))
    level = ((.40 - y) / .38).clamp(0, 1) * (len(basis) - 1)
    ids = torch.arange(len(basis), device=basis.device)
    weights = (1 - (ids - level[:, None]).abs()).clamp_min(0)
    normal = fuse(basis, weights)
    if not spatial:
        return normal, None
    shadow_weights = (1 - (ids - (level[:, None] + .75).clamp_max(len(basis) - 1)).abs()).clamp_min(0)
    return normal, fuse(basis, shadow_weights)


class AdaptiveLUT(nn.Module):
    def __init__(self, size=17, hidden=24, spatial=False, guided=False):
        super().__init__()
        self.size = size
        self.hidden = hidden
        self.basis = nn.Parameter(initial_basis(size))
        self.encoder = nn.Linear(8, hidden)
        self.normal = nn.Linear(hidden, len(LIFTS))
        self.shadow = nn.Linear(hidden, len(LIFTS)) if spatial or guided else None
        self.guide = nn.Sequential(
            nn.AvgPool2d(THUMB_SIDE // MAP_SIDE),
            nn.Conv2d(3, 16, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(16, 16, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(16, 1, 1), nn.Sigmoid(),
        ) if guided else None
        with torch.no_grad():
            self.normal.bias.copy_(torch.tensor([-1.0, -.15, .5, .2]))
            if self.shadow is not None:
                self.shadow.bias.copy_(torch.tensor([-1.4, -.65, .35, .9]))

    def lookup_tables(self, thumb, spatial=True):
        embedding = self.encoder(features(thumb)).relu()
        normal = fuse(self.basis, self.normal(embedding).softmax(dim=1))
        if self.shadow is None or not spatial:
            return normal, None
        return normal, fuse(self.basis, self.shadow(embedding).softmax(dim=1))

    def forward(self, image, thumb, spatial=True, tile=0, refine=False):
        normal, shadow = self.lookup_tables(thumb, spatial)
        guide = self.guide(thumb) if self.guide is not None and shadow is not None else None
        local = local_map(thumb) if shadow is not None and (guide is None or refine) else None
        return apply_luts(image, normal, shadow, local, tile, refine=refine, guide=guide)

    def regularization(self):
        smoothness = self.basis.new_zeros(())
        monotonicity = self.basis.new_zeros(())
        for rgb_channel, axis in enumerate((4, 3, 2)):
            delta = self.basis.diff(dim=axis)
            smoothness += delta.square().mean() * (self.size - 1) ** 2
            monotonicity += (-delta[:, rgb_channel]).relu().mean() * (self.size - 1)
        return smoothness, monotonicity


def smoothstep(x, edge0, edge1):
    t = ((x - edge0) / (edge1 - edge0)).clamp(0, 1)
    return t.square() * (3 - 2 * t)


def detail_base(image):
    reduced = tuple(max(1, edge // 4) for edge in image.shape[-2:])
    return F.interpolate(image, size=reduced, mode="bilinear", align_corners=False, antialias=True)


def apply_luts(image, normal, shadow=None, local=None, tile=0, input_scale=1.0, refine=False, guide=None):
    base = detail_base(image) if refine and shadow is not None else None
    if (image.device.type == "mps" and image.shape[0] == 1 and image.dtype == torch.float32
            and image.is_contiguous() and torch.is_inference_mode_enabled()
            and guide is None and not tile and hasattr(torch.mps, "compile_shader")):
        from .metal import metal_lookup
        return metal_lookup(image, normal, shadow, local, input_scale, base)
    height = image.shape[2]
    tile = tile or height
    darkness = None
    if local is not None:
        luma = F.interpolate(local, size=image.shape[-2:], mode="bilinear", align_corners=False)
        darkness = 1 - smoothstep(luma, .045, .42)
    weight = darkness if guide is None else F.interpolate(
        guide, size=image.shape[-2:], mode="bilinear", align_corners=False)
    source = image
    if base is not None:
        base = F.interpolate(base, size=image.shape[-2:], mode="bilinear", align_corners=False)
        residual = image - base
        amplitude = residual.abs().amax(dim=1, keepdim=True)
        suppress = .88 * darkness * (1 - smoothstep(amplitude, .012, .09))
        source = image - residual * suppress

    def sample(table, grid):
        return F.grid_sample(table, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2)

    pieces = []
    for start in range(0, height, tile):
        stop = min(start + tile, height)
        grid = source[:, :, start:stop].permute(0, 2, 3, 1).unsqueeze(1) * (2 * input_scale) - 1
        mapped = sample(normal, grid)
        if weight is not None:
            mapped = mapped.lerp(sample(shadow, grid), weight[:, :, start:stop])
        pieces.append(mapped.clamp(0, 1))
    return torch.cat(pieces, dim=2) if len(pieces) > 1 else pieces[0]


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = AdaptiveLUT(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint


def export_model(model):
    def layer(item):
        return {"weight": item.weight.detach().cpu().flatten().tolist(),
                "bias": item.bias.detach().cpu().tolist()}

    return {
        "format": "lumalut-v2" if model.guide is not None else "lumalut-v1",
        **({"guide": [layer(m) for m in model.guide if isinstance(m, nn.Conv2d)]}
           if model.guide is not None else {}),
        "size": model.size,
        "basis": model.basis.detach().cpu().permute(0, 2, 3, 4, 1).flatten(1).tolist(),
        "encoder": layer(model.encoder),
        "normal": layer(model.normal),
        "shadow": layer(model.shadow) if model.shadow is not None else None,
    }
