import csv
import math
import sys
from pathlib import Path

import lpips
import torch
from torch.nn import functional as F
from lumalut.benchmark import quality
from lumalut.data import image_tensor, load_manifest, read_rgb
from lumalut.model import apply_luts, load_model, local_map, smoothstep, thumbnail


@torch.inference_mode()
def main(group):
    folder = Path("experiments") / group
    src = Path("data/prepared/uhdll-4k.json")
    manifest = load_manifest(src)
    root = src.parent / manifest["root"]
    models = {seed: load_model(folder / str(seed) / "spatial.pt", "cuda")[0] for seed in (42, 43, 44)}
    perceptual = lpips.LPIPS(net="squeeze", version="0.1", verbose=False).eval().cuda()
    entries = [r for r in manifest["pairs"] if r["split"] == "test"]
    assert len(entries) == 150
    rows = []
    for i, entry in enumerate(entries):
        frame, target = [image_tensor(read_rgb(root / entry[k])).unsqueeze(0).cuda().float() / 255
                         for k in ("input", "gt")]
        thumb = thumbnail(frame)
        luma = F.interpolate(local_map(thumb), size=frame.shape[-2:], mode="bilinear", align_corners=False)
        # Average the actual blend weights AFTER the nonlinear luminance transform.
        weights = 1 - smoothstep(luma, .045, .42)
        constant = weights.mean().view(1, 1, 1, 1)
        for seed, model in models.items():
            a, b = model.lookup_tables(thumb)
            pred = apply_luts(frame, a, b, guide=constant).mul(255).round().div_(255)
            scores = quality(pred, target)
            scores["lpips"] = perceptual(pred, target, normalize=True).item()
            assert all(math.isfinite(x) for x in scores.values())
            rows.append(dict(id=entry["id"], seed=seed, mean_weight=constant.item(),
                             sd_weight=weights.std(correction=0).item(), **scores))
        if (i + 1) % 25 == 0:
            print(group, i + 1, flush=True)
    output = Path("experiments/fixed_mean") / (group + ".csv")
    output.parent.mkdir(exist_ok=True)
    tmp = output.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output)


if __name__ == "__main__":
    main(sys.argv[1])
