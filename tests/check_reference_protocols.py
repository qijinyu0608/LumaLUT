"""Check the published inference protocols using only frozen weights."""
import argparse
import ctypes
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from lumalut.benchmark import quality
from lumalut.data import image_tensor, load_manifest, read_rgb
from lumalut.model import apply_luts, fuse
from lumalut.references import reference_predictor, zeng_classifier


def rgb(tensor):
    return tensor[0].permute(1, 2, 0).contiguous().cpu().numpy()


def verify_zeng(source, output):
    # Compile the original inner loop without the obsolete PyTorch TH wrapper.
    raw = source.read_text()
    kernel = re.search(
        r"^void TriLinearForwardCpu\([^\n]+\)\s*\{.*?^\}", raw, re.M | re.S
    ).group()
    with TemporaryDirectory() as directory:
        src = Path(directory) / "forward.c"
        lib = src.with_suffix(".so")
        src.write_text("#include <math.h>\n" + kernel + "\n")
        subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-ffp-contract=off",
                        str(src), "-o", str(lib), "-lm"], check=True)
        forward = ctypes.CDLL(str(lib)).TriLinearForwardCpu
        array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        forward.argtypes = [array, array, array, ctypes.c_int, ctypes.c_int,
                            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        forward.restype = None
        model = zeng_classifier().eval()
        model.load_state_dict(torch.load(".external/zeng-srgb/classifier.pth", map_location="cpu", weights_only=True))
        weights = torch.load(".external/zeng-srgb/LUTs.pth", map_location="cpu", weights_only=True)
        basis = torch.stack([weights[str(i)]["LUT"] for i in range(3)])
        with output.open("w", encoding="utf-8-sig", newline="") as file, torch.inference_mode():
            writer = csv.writer(file)
            writer.writerow(["id", "path", "raw_max_abs", "raw_mean_abs",
                             "rounded_channels_different", "total_channels", "source_sha256"])
            test_folders = sorted(Path("experiments/uhdll-4k/samples").iterdir())
            for folder in test_folders:
                frame = image_tensor(read_rgb(folder / "input.png")).unsqueeze(0).float() / 255
                table = fuse(basis, model.model(frame).flatten(1))
                dim = table.shape[-1]
                reference = np.empty(frame.shape, dtype=np.float32)
                forward(table.contiguous().numpy(), frame.numpy(), reference, dim,
                        dim ** 3, 1.0001 / (dim - 1), frame.shape[-1], frame.shape[-2], 3)
                official = np.clip(reference * 255 + 0.5, 0, 255).astype(np.uint8)
                for path in ("cpu", "mps") if torch.backends.mps.is_available() else ("cpu",):
                    actual = apply_luts(
                        frame.to(path), table.to(path), input_scale=1 / 1.0001
                    ).cpu().numpy()
                    delta_visible = np.count_nonzero(np.rint(actual.clip(0, 1) * 255) != official)
                    # The portable implementation clips; compare the same [0,1] domain.
                    delta = np.abs(actual.clip(0, 1) - reference.clip(0, 1))
                    writer.writerow([folder.name, path, delta.max(), delta.mean(),
                                     delta_visible, delta.size, hashlib.sha256(source.read_bytes()).hexdigest()])


def verify_uhdfour(limit, output):
    from skimage.metrics import structural_similarity

    manifest_file = Path("data/prepared/uhdll-4k.json")
    manifest = load_manifest(manifest_file)
    root = manifest_file.parent / manifest["root"]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    predict = reference_predictor("uhdfour", ".external/uhdfour-reference",
                                  ".external/UHD_checkpoint.pt", device)
    pairs = [row for row in manifest["pairs"] if row["split"] == "test"][:limit]
    with output.open("w", encoding="utf-8-sig", newline="") as file, torch.inference_mode():
        writer = csv.writer(file)
        writer.writerow(["id", "psnr_float", "ssim_uniform_float", "psnr_quantized",
                         "ssim_gaussian_quantized", "ssim_uniform_quantized"])
        for index, row in enumerate(pairs, 1):
            image, target = [
                image_tensor(read_rgb(root / row[key]))
                .unsqueeze(0).to(device, dtype=torch.float32) / 255
                for key in ("input", "gt")
            ]
            raw = predict(image)
            quantized = raw.clamp(0, 1).mul(255).round().div(255)
            target_rgb = rgb(target)
            # channel_axis replaces the author's multichannel=True on current scikit-image.
            options = dict(data_range=1, channel_axis=-1, gaussian_weights=False, win_size=7)
            float_ssim = structural_similarity(rgb(raw), target_rgb, **options)
            quantized_ssim = structural_similarity(rgb(quantized), target_rgb, **options)
            float_psnr = (-10 * (raw - target).square().mean().log10()).item()
            archived = quality(quantized, target)
            writer.writerow([row["id"], float_psnr, float_ssim, archived["psnr"],
                             archived["ssim"], quantized_ssim])
            if index % 15 == 0:
                print(f"UHDFour {index}/{len(pairs)}", flush=True)


@torch.inference_mode()
def verify_hvi(output):
    """Check the published --lol path before and after its ToPILImage conversion."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from torchvision.transforms import ToPILImage, ToTensor

    source = Path(".external/HVI-CIDNet")
    sys.path.insert(0, str(source.resolve()))
    try:
        from net.CIDNet import CIDNet
    finally:
        sys.path.pop(0)
    weights = Path(".external/wo_perc.pth")
    model = CIDNet().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.trans.gated = True
    predict = reference_predictor("hvi_cidnet", source, weights, torch.device("cpu"))
    manifest_file = Path("data/prepared/LOL-v1.json")
    data = load_manifest(manifest_file)
    root = manifest_file.parent / data["root"]
    run = json.loads(Path("experiments/cross/LOL-v1/main/report.json").read_text())
    archived = {r["id"]: r for r in run["per_image"] if r["method"] == "hvi_cidnet"}
    assert len(archived) == len(data["pairs"]) == 15
    torch.set_num_threads(2)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "max_float_difference", "pil_psnr", "pil_ssim", "round_psnr", "round_ssim",
                         "archived_psnr", "archived_ssim"])
        for row in data["pairs"]:
            image = read_rgb(root / row["input"])
            gt = np.asarray(read_rgb(root / row["gt"]))
            official = model(ToTensor()(image).unsqueeze(0) ** 1.0)
            local = predict(image_tensor(image).unsqueeze(0).float() / 255)
            delta = (official - local).abs().max().item()
            assert delta < 1e-5, (row["id"], delta)
            scores = []
            for array in (np.asarray(ToPILImage()(official[0].clamp(0, 1))),
                          rgb(local.clamp(0, 1).mul(255).round().byte())):
                scores.extend([peak_signal_noise_ratio(gt, array, data_range=255),
                               structural_similarity(gt, array, channel_axis=-1, data_range=255,
                                                     gaussian_weights=True, sigma=1.5, use_sample_covariance=False)])
            record = archived[row["id"]]
            writer.writerow([row["id"], delta, *scores, record["psnr"], record["ssim"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--zeng-c", type=Path)
    choice.add_argument("--uhdfour", action="store_true")
    choice.add_argument("--hvi-cidnet", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.zeng_c:
        verify_zeng(args.zeng_c, args.output)
    elif args.hvi_cidnet:
        verify_hvi(args.output)
    else:
        verify_uhdfour(args.limit, args.output)
