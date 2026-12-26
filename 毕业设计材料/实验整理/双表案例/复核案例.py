"""从项目根目录运行。仅加载现有权重，先推理整图，再裁剪输出。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from lumalut.benchmark import quality
from lumalut.data import read_rgb, image_tensor
from lumalut.model import load_model, thumbnail
from lumalut.references import reference_predictor

out = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--near-median", action="store_true", help="补测 PSNR 与 SSIM 同升组的近中位案例")
args = parser.parse_args()
sample_ids = {"945", "1637"}
if args.near_median:
    with (out / "150张方向统计.csv").open(encoding="utf-8-sig") as file:
        row = next(row for row in csv.DictReader(file) if row["PSNR"] == row["SSIM"] == "升")
    sample_ids = {row["近中位样本"].split("_")[0]}
device = torch.device("mps")
manifest = Path("data/prepared/uhdll-4k.json")
data = json.loads(manifest.read_text())
root = manifest.parent / data["root"]
hist = json.loads(Path("experiments/uhdll-4k/report.json").read_text())
previous = {(r["id"], r["method"]): r for r in hist["per_image"]}
global_model, _ = load_model("experiments/global.pt", device)
spatial_model, _ = load_model("experiments/spatial.pt", device)
zeng = reference_predictor("zeng", ".external/zeng-srgb/classifier.pth", ".external/zeng-srgb/LUTs.pth", device)
labels = {"input":"低光输入", "zeng":"原论文 · FiveK 权重", "learned_global":"自研全局版",
          "learned_no_spatial":"双表权重 · 关闭混合", "learned_spatial":"双表权重 · 开启混合", "gt":"参考真值"}
font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 18)
rows = []
with torch.inference_mode():
    for e in data["pairs"]:
        sid = e["id"].split("_")[0]
        if sid not in sample_ids:
            continue
        frame, gt = [image_tensor(read_rgb(root/e[k])).unsqueeze(0).to(device, dtype=torch.float32)/255 for k in ("input","gt")]
        thumb = thumbnail(frame)
        images = {"input":frame, "zeng":zeng(frame), "learned_global":global_model(frame,thumb),
                  "learned_no_spatial":spatial_model(frame,thumb,spatial=False),
                  "learned_spatial":spatial_model(frame,thumb), "gt":gt}
        arrays = {}
        for name, img in images.items():
            q = img.clamp(0,1).mul(255).round().div(255)
            arr = q[0].permute(1,2,0).mul(255).round().byte().cpu().numpy()
            arrays[name] = arr
            if name!="gt":
                score=quality(q,gt)
                old=previous[e["id"],name]
                assert abs(score["psnr"]-old["psnr"])<0.0001 and abs(score["ssim"]-old["ssim"])<0.00001
                rows.append([sid,"full",0,0,3840,2160,name,score["psnr"],score["ssim"],None])
        regions = [("center", 1792, 952)]
        if not args.near_median:
            def squared_error(name):
                return ((arrays[name].astype(np.float32)-arrays["gt"])**2).mean(axis=2)

            change = squared_error("learned_no_spatial")-squared_error("learned_spatial")
            tiles = [(float(change[y:y+256,x:x+256].mean()),x,y)
                     for y in range(0,2160-255,256) for x in range(0,3840-255,256)]
            _,ex,ey = (max if sid=="945" else min)(tiles)
            regions.append(("extreme", ex, ey))
        for region,x,y in regions:
            board=Image.new("RGB",(816,788),"white")
            draw=ImageDraw.Draw(board)
            overview=Image.fromarray(arrays["gt"]).resize((320,180),Image.Resampling.LANCZOS)
            board.paste(overview,(12,8))
            draw.rectangle((12+x/12,8+y/12,12+(x+256)/12,8+(y+256)/12),outline="#ff4500",width=2)
            for j,line in enumerate([f"UHD-LL   {sid}","参考图定位 · 红框为裁剪区域",f"左上角 ({x}, {y})   256 × 256 px","各面板同坐标，原像素显示"]):
                draw.text((352,20+j*36),line,font=font,fill="#182e38")
            for i,(name,title) in enumerate(labels.items()):
                crop=arrays[name][y:y+256,x:x+256]
                px=12+i%3*268
                py=198+i//3*294
                board.paste(Image.fromarray(crop),(px,py+27));draw.text((px,py),title,font=font,fill="#182e38")
                if name!="gt":
                    target=arrays["gt"][y:y+256,x:x+256]
                    v,t=[torch.from_numpy(a.copy()).permute(2,0,1).unsqueeze(0).float()/255 for a in (crop,target)]
                    score=quality(v,t)
                    bias=float((crop.astype(float)-target).mean((0,1)) @ np.array([.2126,.7152,.0722]))
                    rows.append([sid,region,x,y,256,256,name,score["psnr"],score["ssim"],bias])
            board.save(out/f"{sid}-{region}.png")
filename = "近中位区域与全图指标.csv" if args.near_median else "区域与全图指标.csv"
with (out/filename).open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f);w.writerow(["id","region","x","y","width","height","method","psnr_db","ssim","mean_luma_bias_8bit"]);w.writerows(rows)
