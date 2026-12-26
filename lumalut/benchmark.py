"""Benchmark matched 4K inputs, fixed-weight ablations and downsampling."""
from collections import defaultdict
import csv
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import platform
import statistics
import subprocess
from threading import Event, Thread
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .data import dump_json, image_tensor, load_manifest, read_rgb
from .references import ARCHITECTURES, reference_predictor, tiled_prediction
from .model import apply_luts, heuristic_basis, initial_basis, load_model, local_map, smoothstep, thumbnail


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip() + f" ({device.type.upper()})"
    return f"{platform.machine()} ({device.type.upper()})"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def memory_probe(operation, device):
    """Incremental live allocations, separate from the timed repetitions."""
    sync(device)
    if device.type == "cuda":
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        result = operation()
        sync(device)
        peak = torch.cuda.max_memory_allocated(device)
    else:
        allocated = torch.mps.current_allocated_memory
        baseline = allocated()
        samples = [baseline]
        stop = Event()

        def sample():
            while not stop.is_set():
                samples.append(allocated())
                stop.wait(.001)

        worker = Thread(target=sample, daemon=True)
        worker.start()
        try:
            result = operation()
            sync(device)
            samples.append(allocated())
        finally:
            stop.set()
            worker.join()
        peak = max(samples)
    mib = 1024 ** 2
    return result, (peak - baseline) / mib, peak / mib


def ssim(x, y):
    # RGB, Gaussian window 11x11, sigma 1.5, valid region, population covariance.
    offsets = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    kernel = (-offsets.square() / (2 * 1.5 ** 2)).exp()
    kernel /= kernel.sum()
    horizontal = kernel.view(1, 1, 1, 11).expand(3, 1, 1, 11).contiguous()
    vertical = kernel.view(1, 1, 11, 1).expand(3, 1, 11, 1).contiguous()

    def blur(z):
        return F.conv2d(F.conv2d(z, horizontal, groups=3), vertical, groups=3)

    ux, uy = blur(x), blur(y)
    ux2, uy2, uxy = ux.square(), uy.square(), ux * uy
    vx, vy, vxy = blur(x.square()) - ux2, blur(y.square()) - uy2, blur(x * y) - uxy
    return (((2 * uxy + .01 ** 2) * (2 * vxy + .03 ** 2)) /
            ((ux2 + uy2 + .01 ** 2) * (vx + vy + .03 ** 2))).mean().item()


def quality(prediction, target):
    mse = (prediction - target).square().mean().item()
    dx = prediction.diff(dim=3) - target.diff(dim=3)
    dy = prediction.diff(dim=2) - target.diff(dim=2)
    gradient_mae = (dx.abs().mean() + dy.abs().mean()).item() / 2
    return {"psnr": -10 * np.log10(max(mse, 1e-12)), "ssim": ssim(prediction, target), "gradient_mae": gradient_mae}


def save_image(tensor, path):
    array = tensor.squeeze(0).permute(1, 2, 0).mul(255).round().to(torch.uint8).cpu().numpy()
    Image.fromarray(array).save(path)


def resize_small(frame, width):
    h, w = frame.shape[-2:]
    ratio = min(1, width / max(h, w))
    # align_corners=False models standard pixel-centered resize.
    return F.interpolate(frame, size=(max(1, round(h * ratio)), max(1, round(w * ratio))),
                         mode="bilinear", align_corners=False, antialias=True)


def collect_summary(records, metrics):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["method"]].append(record)
    summary = {}
    for method, group in grouped.items():
        summary[method] = {}
        for metric in metrics:
            values = [record[metric] for record in group if record[metric] is not None]
            if not values:
                summary[method][metric] = None
            elif metric == "ms":
                summary[method][metric] = statistics.median(values)
            elif metric.endswith("_mib") or metric == "memory_mib":
                summary[method][metric] = max(values)
            else:
                summary[method][metric] = statistics.mean(values)
        times = [value for row in group for value in row["repeats_ms"]]
        summary[method]["p95_ms"] = float(np.percentile(times, 95)) if times else None
    return summary


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def benchmark_methods(args, device):
    basis = initial_basis(33, device)
    global_model, global_meta = load_model(args.global_model, device) if args.global_model else (None, None)
    spatial_model, spatial_meta = load_model(args.spatial_model, device) if args.spatial_model else (None, None)
    if spatial_model is not None and spatial_model.shadow is None:
        raise ValueError("--spatial-model 需要含局部 LUT 的权重")
    if global_model is not None and global_model.shadow is not None:
        raise ValueError("--global-model 需要全局 LUT 权重")
    if args.methods and "global_refined" in args.methods and global_model is None:
        raise ValueError("global_refined 需要通过 --global-model 指定全局 LUT 权重")
    if args.methods and "flat_guide" in args.methods and (spatial_model is None or spatial_model.guide is None):
        raise ValueError("flat_guide 需要通过 --spatial-model 指定可学习引导权重")
    if args.methods and "fixed_mean" in args.methods and (spatial_model is None or spatial_model.guide is not None):
        raise ValueError("fixed_mean 需要通过 --spatial-model 指定固定引导权重")

    def builtin(frame, spatial=False):
        thumb = thumbnail(frame)
        normal, shadow = heuristic_basis(basis, thumb, spatial)
        return apply_luts(frame, normal, shadow, local_map(thumb) if spatial else None, args.tile)

    def downsample(enhancer, frame):
        small = resize_small(frame, args.down_width)
        result = enhancer(small)
        return F.interpolate(result, size=frame.shape[-2:], mode="bilinear", align_corners=False)

    methods = {
        "input": lambda frame: frame,
        "gamma": lambda frame: frame.pow(.55),
        "global": builtin,
        "spatial": lambda frame: builtin(frame, True),
        "downsample": lambda frame: downsample(lambda small: builtin(small, True), frame),
    }
    if global_model is not None:
        methods["learned_global"] = lambda frame: global_model(frame, thumbnail(frame), tile=args.tile)
        if args.methods and "global_refined" in args.methods:
            def refined_global(frame):
                thumb = thumbnail(frame)
                table, _ = global_model.lookup_tables(thumb)
                return apply_luts(frame, table, table, local_map(thumb), args.tile, refine=True)
            methods["global_refined"] = refined_global
    if spatial_model is not None:
        def spatial_predict(frame):
            return spatial_model(frame, thumbnail(frame), tile=args.tile)
        methods.update({
            "learned_spatial": spatial_predict,
            "learned_refined": lambda frame: spatial_model(frame, thumbnail(frame), tile=args.tile, refine=True),
            "learned_no_spatial": lambda frame: spatial_model(frame, thumbnail(frame), spatial=False, tile=args.tile),
            "learned_downsample": lambda frame: downsample(spatial_predict, frame),
        })
        if args.methods and "flat_guide" in args.methods:
            def flat_guide(frame):
                thumb = thumbnail(frame)
                normal, shadow = spatial_model.lookup_tables(thumb)
                guide = spatial_model.guide(thumb)
                return apply_luts(frame, normal, shadow, tile=args.tile,
                                  guide=guide.mean((2, 3), keepdim=True).expand_as(guide))
            methods["flat_guide"] = flat_guide
        if args.methods and "fixed_mean" in args.methods:
            def fixed_mean(frame):
                thumb = thumbnail(frame)
                normal, shadow = spatial_model.lookup_tables(thumb)
                luma = F.interpolate(local_map(thumb), size=frame.shape[-2:], mode="bilinear", align_corners=False)
                # The protocol averages the nonlinear blend weights at full resolution.
                guide = (1 - smoothstep(luma, .045, .42)).mean((2, 3), keepdim=True)
                return apply_luts(frame, normal, shadow, tile=args.tile, guide=guide)
            methods["fixed_mean"] = fixed_mean
    if args.reference:
        for method, source, weight in args.reference:
            predictor = reference_predictor(method, source, weight, device, getattr(args, "retinex_ffn_rows", 0))
            if getattr(args, "reference_tiles", False) and method in ("retinexformer", "hvi_cidnet"):
                predictor = partial(tiled_prediction, predictor)
            if getattr(args, "downsample_references", False):
                predictor = partial(downsample, predictor)
            methods[method] = predictor
    if args.methods:
        methods = {key: methods[key] for key in args.methods}
    return methods, global_meta, spatial_meta


@torch.inference_mode()
def benchmark(args, device):
    manifest = load_manifest(args.manifest)
    entries = [item for item in manifest["pairs"] if item["split"] == args.split]
    if args.limit:
        entries = entries[:args.limit]
    if not entries:
        raise ValueError(f"数据清单没有 {args.split} 样本")
    root = args.manifest.parent / manifest["root"]
    methods, global_meta, spatial_meta = benchmark_methods(args, device)

    if args.lpips:
        import lpips
        perceptual = lpips.LPIPS(net="squeeze", version="0.1", verbose=False).eval().to(device)
    args.output.mkdir(parents=True, exist_ok=True)
    label = {"mps": "MPS 采样增量 MiB", "cuda": "CUDA 峰值增量 MiB", "cpu": "显存 MiB"}[device.type]
    metrics = ["ms", "psnr", "ssim", "gradient_mae", "memory_mib", "total_allocated_mib"]
    if args.lpips:
        metrics.append("lpips")
    note = "耗时含模型前向、查表及所需缩放和拼接，不含读盘、传输、指标计算与编码。"
    if device.type == "mps":
        note += "MPS 为 1 ms 轮询捕捉到的 PyTorch 活跃分配增量，瞬时峰值可能更高。"
    elif device.type == "cuda":
        note += "CUDA 显存为 PyTorch 实测峰值相对已载入输入和权重的增量。"
    report = {
        "dataset": manifest["dataset"],
        "split": args.split,
        "device": str(device),
        "device_name": device_name(device),
        "pytorch": str(torch.__version__),
        "platform": platform.platform(),
        "resolutions": sorted({f"{i['width']}×{i['height']}" for i in entries}),
        "images": len(entries), "warmup": args.warmup, "repeats": args.repeats,
        "memory_label": label, "tile_rows": args.tile, "downsample_long_edge": args.down_width,
        "manifest": {"path": str(args.manifest), "sha256": sha256(args.manifest)},
        "checkpoints": {
            key: {"path": str(path), "sha256": sha256(path), "epoch": meta["epoch"], "val_psnr": meta["val_psnr"]}
            for key, path, meta in [("global", args.global_model, global_meta), ("spatial", args.spatial_model, spatial_meta)] if path
        },
        "references": [{"method": method, "source": source, "checkpoint": weight, "sha256": sha256(Path(weight)),
                        "source_sha256": sha256(Path(source) if method == "zeng" else Path(source) / ARCHITECTURES[method])}
                       for method, source, weight in args.reference or [] if method in methods],
        "methods": list(methods), "save_samples": args.save_samples, "skip_memory": args.skip_memory,
        "note": note,
    }
    for ref in report["references"]:
        if ref["method"] == "retinexformer" and args.retinex_ffn_rows:
            ref["ffn_rows"] = args.retinex_ffn_rows
            report["note"] += f"Retinexformer 仅在局部前馈层每 {args.retinex_ffn_rows} 行分段计算，段间额外读取一行上下文。"
        if ref["method"] == "hvi_cidnet":
            net = Path(ref["source"]) / "net"
            ref["dependencies"] = {name: sha256(net / name) for name in
                                   ("HVI_transform.py", "LCA.py", "transformer_utils.py")}
    if args.reference_tiles:
        report["reference_tiles"] = [m for m in ("retinexformer", "hvi_cidnet") if m in methods]
        report["note"] += "Retinexformer 和 HVI-CIDNet 使用 1024×784 原像素分块，保留 960×720 核心区，内部每侧至少 32 像素上下文。"
    if getattr(args, "downsample_references", False):
        report["downsample_references"] = [r["method"] for r in report["references"]]
        report["note"] += f"外部模型缩至长边 {args.down_width} 像素再增强，恢复到原尺寸后与同一真值比较。"
    if args.lpips:
        report["lpips_protocol"] = {
            "network": "squeeze", "version": "0.1", "device": str(device),
            "dtype": "float32", "reference": "paired 8-bit RGB",
            "package": version("lpips"), "torchvision": version("torchvision"),
            "trunk_sha256": sha256(Path(torch.hub.get_dir()) / "checkpoints/squeezenet1_1-b8a52dc0.pth"),
            "calibration_sha256": sha256(Path(lpips.__file__).parent / "weights/v0.1/squeeze.pth"),
        }

    # A partial run is valid only for the same inputs, models and measurement settings.
    partial_path = args.output / "partial.json"
    records = []
    if args.resume:
        saved = json.loads(partial_path.read_text())
        records = saved.pop("per_image")
        if saved != report:
            raise ValueError("续跑配置、清单或模型摘要和上次不一致")
        keys = [(entry["id"], name) for entry in entries for name in methods]
        if len(records) % len(methods) or [(r["id"], r["method"]) for r in records] != keys[:len(records)]:
            raise ValueError("断点样本与清单不一致")
    start_index = len(records) // len(methods)
    for index, entry in enumerate(entries[start_index:], start_index):
        if device.type == "mps" and ("hvi_cidnet" in methods or "retinexformer" in methods):
            # Release cached 4K buffers before warm-up, outside timed calls.
            torch.mps.empty_cache()
        frame, target = [image_tensor(read_rgb(root / entry[key])).unsqueeze(0).to(device=device, dtype=torch.float32) / 255
                         for key in ("input", "gt")]
        if min(frame.shape[-2:]) < 11:
            raise ValueError(f"{entry['id']} 图像太小（SSIM 窗口为 11×11）")
        print(f"{index + 1}/{len(entries)} {entry['id']} {entry['width']}×{entry['height']}", flush=True)
        sample_dir = args.output / "samples" / entry["id"] if index < args.save_samples else None
        if sample_dir:
            sample_dir.mkdir(parents=True, exist_ok=True)
            save_image(frame, sample_dir / "input.png")
            save_image(target, sample_dir / "gt.png")
        for name, method in methods.items():
            operation = partial(method, frame)
            repeats = []
            memory_mib = total_mib = None
            if name == "input":
                prediction = frame
            else:
                for _ in range(args.warmup):
                    warm = operation()
                    sync(device)
                    del warm
                measure_memory = device.type != "cpu" and not args.skip_memory
                for repeat in range(args.repeats):
                    sync(device)
                    start = time.perf_counter()
                    prediction = operation()
                    sync(device)
                    repeats.append((time.perf_counter() - start) * 1000)
                    if measure_memory or repeat + 1 < args.repeats:
                        del prediction
                if measure_memory:
                    # Score the probe output, without a sixth 4K forward.
                    prediction, memory_mib, total_mib = memory_probe(operation, device)
            if prediction.shape != target.shape or prediction.shape != frame.shape:
                raise ValueError(f"{entry['id']} {name} 的输出、输入与真值尺寸不一致")
            if not torch.isfinite(prediction).all().item():
                raise ValueError(f"{entry['id']} {name} 输出含 NaN 或无穷值")
            prediction = prediction.clamp(0, 1).mul(255).round().div_(255)
            result = quality(prediction, target)
            if args.lpips:
                result["lpips"] = perceptual(prediction, target, normalize=True).item()
            if not all(np.isfinite(value) for value in result.values()):
                raise ValueError(f"{entry['id']} {name} 存在非有限指标")
            record = {"id": entry["id"], "width": entry["width"], "height": entry["height"], "method": name,
                      "ms": statistics.median(repeats) if repeats else None, "repeats_ms": repeats,
                      "memory_mib": memory_mib,
                      "total_allocated_mib": total_mib, **result}
            records.append(record)
            if sample_dir and name != "input":
                save_image(prediction, sample_dir / f"{name}.png")
            del prediction, operation
        del frame, target
        dump_json(partial_path, {**report, "per_image": records}, indent=None)

    report["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    report["summary"] = collect_summary(records, metrics)
    report["per_image"] = records
    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    dump_json(args.output / "report.json", report)
    if args.publish:
        dump_json(args.publish, report)
    partial_path.unlink()
    print(f"已写入 {args.output / 'report.json'}", flush=True)
