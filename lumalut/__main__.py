"""LumaLUT's local experiment command line."""
import argparse
from pathlib import Path

import torch

from .benchmark import benchmark
from .data import dump_json, prepare
from .model import export_model, load_model
from .train import resolve_device, train


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("须为正整数")
    return n


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("须为非负整数")
    return n


def main():
    parser = argparse.ArgumentParser(description="LumaLUT 数据、训练与评测")
    command = parser.add_subparsers(dest="command", required=True)
    data = command.add_parser("prepare", help="检查 UHD-LL 配对，划分验证集并生成训练缩略图")
    data.add_argument("root", type=Path)
    data.add_argument("--output", type=Path, default=Path("data/prepared/pairs.json"))
    data.add_argument("--dataset", default="UHD-LL")
    data.add_argument("--train-side", type=positive, default=256)
    data.add_argument("--val-fraction", type=float, default=.1)
    data.add_argument("--seed", type=int, default=42)
    data.add_argument("--require-4k", action="store_true")
    data.add_argument("--group-by-gt", action="store_true", help="按参考图文件摘要分组留出验证集")
    data.add_argument("--test-only", action="store_true", help="只检查测试集，不生成训练缓存")

    training = command.add_parser("train", help="训练一种 LUT 模型")
    training.add_argument("manifest", type=Path)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--variant", choices=("global", "spatial", "guided"), required=True)
    training.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    training.add_argument("--size", type=int, choices=range(2, 34), default=17, metavar="2..33")
    training.add_argument("--hidden", type=int, choices=range(1, 129), default=24, metavar="1..128")
    training.add_argument("--batch", type=positive, default=8)
    training.add_argument("--epochs", type=positive, default=30)
    training.add_argument("--lr", type=float, default=.006)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--paired", action="store_true", help="初始化后重置随机种子，对齐不同结构的训练翻转序列")
    training.add_argument("--smoothness", type=float, default=.001)
    training.add_argument("--monotonicity", type=float, default=.05)

    bench = command.add_parser("benchmark", help="评测画质、4K 推理耗时与显存分配")
    bench.add_argument("manifest", type=Path)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--resume", action="store_true", help="从同一输出目录的 partial.json 恢复已完成的整张测试图")
    bench.add_argument("--publish", type=Path, help="生成浏览器可读汇总，如 web/benchmark.json")
    bench.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    bench.add_argument("--global-model", type=Path)
    bench.add_argument("--spatial-model", type=Path)
    bench.add_argument("--reference", action="append", nargs=3,
                       metavar=("METHOD", "SOURCE", "WEIGHTS"), help="使用官方基线，支持 uhdfour、zeng、zero_dce、retinexformer 和 hvi_cidnet")
    bench.add_argument("--retinex-ffn-rows", type=nonnegative, default=0,
                       help="仅分行计算 Retinexformer 的局部前馈层，保留整图注意力，0 使用原实现")
    reference_scale = bench.add_mutually_exclusive_group()
    reference_scale.add_argument("--reference-tiles", action="store_true",
                                 help="仅对 Retinexformer 和 HVI-CIDNet 使用原像素 1024×784 分块")
    reference_scale.add_argument("--downsample-references", action="store_true",
                                 help="将外部模型输入缩到 --down-width 长边，输出还原到原图尺寸后评分")
    bench.add_argument("--lpips", action="store_true", help="附测原尺寸 LPIPS-Squeeze v0.1")
    bench.add_argument("--methods", nargs="+", help="仅运行指定方法")
    bench.add_argument("--split", choices=("val", "test"), default="test")
    bench.add_argument("--down-width", type=positive, default=960)
    bench.add_argument("--tile", type=nonnegative, default=0, help="沿高度分块，0 表示整图查表（MPS 使用 Metal）")
    bench.add_argument("--limit", type=nonnegative, default=0)
    bench.add_argument("--warmup", type=nonnegative, default=1)
    bench.add_argument("--repeats", type=positive, default=3)
    bench.add_argument("--skip-memory", action="store_true", help="只测速度和画质")
    bench.add_argument("--save-samples", type=nonnegative, default=0)

    export = command.add_parser("export-web", help="将训练的 .pt 权重导出为浏览器 JSON")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            if not 0 < args.val_fraction < 1:
                parser.error("--val-fraction 需要在 0 和 1 之间")
            prepare(args.root, args.output, args.dataset, args.train_side,
                    args.val_fraction, args.seed, args.require_4k, args.test_only, args.group_by_gt)
        elif args.command == "export-web":
            model, _ = load_model(args.checkpoint, torch.device("cpu"))
            dump_json(args.output, export_model(model), indent=None)
            print(f"已导出 {args.output}")
        else:
            torch.set_num_threads(8)
            device = resolve_device(args.device)
            if args.command == "train":
                if not args.lr > 0 or min(args.smoothness, args.monotonicity) < 0:
                    parser.error("学习率须为正，正则权重为非负")
                train(args, device)
            else:
                benchmark(args, device)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"LumaLUT · {error}\n")


if __name__ == "__main__":
    main()
