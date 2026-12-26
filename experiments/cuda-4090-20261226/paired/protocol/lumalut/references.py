"""Adapters for published low-light enhancement and LUT checkpoints."""
from functools import partial
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .model import apply_luts, fuse


def zeng_classifier():
    # Classifier architecture and parameter names from Hui Zeng et al. (Apache-2.0).
    layers = [nn.Upsample(size=(256, 256), mode="bilinear", align_corners=False)]
    width = 3
    for i, depth in enumerate((16, 32, 64, 128, 128)):
        layers.extend([nn.Conv2d(width, depth, 3, stride=2, padding=1), nn.LeakyReLU(.2)])
        if i < 4:
            layers.append(nn.InstanceNorm2d(depth, affine=True))
        width = depth
    layers.extend([nn.Dropout(.5), nn.Conv2d(128, 3, 8)])
    model = nn.Module()
    model.model = nn.Sequential(*layers)
    return model


ARCHITECTURES = {
    "uhdfour": "src/EnhanceN_arch.py",
    "zero_dce": "Zero-DCE_code/model.py",
    "retinexformer": "basicsr/models/archs/RetinexFormer_arch.py",
    "hvi_cidnet": "net/CIDNet.py",
}


def tiled_prediction(predict, frame):
    """Stitch native pixels, retaining 32 px of context on each internal side."""
    height, width = frame.shape[-2:]
    result = torch.empty_like(frame)
    for y in range(0, height, 720):
        for x in range(0, width, 960):
            bottom, right = min(y + 720, height), min(x + 960, width)
            # Shift boundary tiles inward so every forward has the same shape.
            top = max(0, min(y - 32, height - 784))
            left = max(0, min(x - 32, width - 1024))
            patch = predict(frame[:, :, top:top + 784, left:left + 1024].contiguous())
            result[:, :, y:bottom, x:right] = patch[:, :, y-top:bottom-top, x-left:right-left]
    return result


def ffn_by_rows(forward, rows, x):
    """Retinexformer's FFN is 1x1, GELU, 3x3 depthwise, GELU, 1x1 on BHWC inputs."""
    height = x.shape[1]
    if height <= rows:
        return forward(x)
    result = torch.empty_like(x)
    for y in range(0, height, rows):
        end = min(y + rows, height)
        # A single 3x3 convolution requires exactly one halo row on each side.
        start = max(y - 1, 0)
        result[:, y:end] = forward(x[:, start:end + 1])[:, y - start:end - start]
    return result


def load_reference_model(method, source, weight, device, ffn_rows=0):
    architecture = Path(source) / ARCHITECTURES[method]
    spec = importlib.util.spec_from_file_location(method + "_reference", architecture)
    module = importlib.util.module_from_spec(spec)
    # CIDNet imports sibling modules via absolute net.* paths.
    sys.path.insert(0, str(Path(source).resolve()))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    if method == "uhdfour":
        model = module.InteractNet()
    elif method == "zero_dce":
        model = module.enhance_net_nopool()
    elif method == "retinexformer":
        model = module.RetinexFormer(n_feat=40, stage=1, num_blocks=[1, 2, 2])
        checkpoint = checkpoint["params"]
    else:
        model = module.CIDNet()
        model.trans.gated = True  # eval.py --lol (wo_perc.pth)
    model.load_state_dict({key.removeprefix("module."): value for key, value in checkpoint.items()})
    model.to(device).eval()

    if method == "retinexformer" and ffn_rows:
        for block in model.modules():
            if isinstance(block, module.FeedForward):
                block.forward = partial(ffn_by_rows, block.forward, ffn_rows)
    return model


def reference_predictor(method, source, weight, device, ffn_rows=0):
    if method in ARCHITECTURES:
        model = load_reference_model(method, source, weight, device, ffn_rows)

        def predict(frame):
            height, width = frame.shape[-2:]
            extra_h, extra_w = (-height) % 8, (-width) % 8
            if method != "zero_dce" and (extra_h or extra_w):
                frame = F.pad(frame, (0, extra_w, 0, extra_h), mode="replicate")
            output = model(frame)
            if method == "uhdfour":
                output = output[0]
            elif method == "zero_dce":
                output = output[1]  # final curve, not the intermediate fourth iteration
            return output[:, :, :height, :width]

        return predict
    if method == "zeng":
        # SOURCE points to the official classifier.pth and WEIGHTS to LUTs.pth.
        model = zeng_classifier()
        model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
        model.to(device).eval()
        checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
        basis = torch.stack([checkpoint[str(i)]["LUT"] for i in range(3)]).to(device)

        def predict(frame):
            coefficients = model.model(frame).flatten(1)
            table = fuse(basis, coefficients)
            return apply_luts(frame, table, input_scale=1 / 1.0001)

        return predict
    raise ValueError(f"无法识别的官方基线 {method}")
