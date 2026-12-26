"""从仓库根目录运行，仅核对原始记录与论文引用表，输出四组消融统计。"""
import ast
import csv
import hashlib
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean, median

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
source = root / "experiments/uhdll-4k"
report = json.loads((source / "report.json").read_text())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(actual, recorded):
    if actual is None:
        assert recorded is None or recorded == "", recorded
    else:
        assert isclose(actual, float(recorded), rel_tol=1e-11, abs_tol=1e-12), (actual, recorded)


def verify_hash(path, digest):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, path


manifest = root / report["manifest"]["path"]
verify_hash(manifest, report["manifest"]["sha256"])
for ck in report["checkpoints"].values():
    verify_hash(root / ck["path"], ck["sha256"])
for ref in report["references"]:
    verify_hash(root / ref["checkpoint"], ref["sha256"])
    path = root / ref["source"]
    verify_hash(path / "src/EnhanceN_arch.py" if path.is_dir() else path, ref["source_sha256"])

ids = {r["id"] for r in json.loads(manifest.read_text())["pairs"] if r["split"] == "test"}
records = report["per_image"]
idx = {(r["id"], r["method"]): r for r in records}
methods = set(report["summary"])
assert len(ids) == 150 and len(methods) == 12 and len(records) == 1800
assert set(idx) == {(i, m) for i in ids for m in methods}
raw = read_csv(source / "per_image.csv")
assert len(raw) == len(idx) == len({(r["id"], r["method"]) for r in raw})
for row in raw:
    r = idx[row["id"], row["method"]]
    assert (r["width"], r["height"]) == (int(row["width"]), int(row["height"])) == (3840, 2160)
    assert r["repeats_ms"] == ast.literal_eval(row["repeats_ms"])
    for key in ("ms", "memory_mib", "total_allocated_mib", "psnr", "ssim", "gradient_mae"):
        check(r[key], row[key])

columns = dict(psnr="PSNR_dB_mean", ssim="SSIM_mean", gradient_mae="gradient_MAE_mean",
               ms="inference_ms_median", p95_ms="inference_ms_p95", memory_mib="MPS_sampled_increment_MiB_max")
table = read_csv(here / "4K对比总表.csv")
assert len(table) == len(methods) and {r["method"] for r in table} == methods
for row in table:
    method = row["method"]
    assert int(row["images"]) == len(ids)
    group = [idx[i, method] for i in sorted(ids)]
    values = {k:mean(r[k] for r in group) for k in ("psnr","ssim","gradient_mae")}
    times = [t for r in group for t in r["repeats_ms"]]
    assert all(len(r["repeats_ms"]) == (0 if method == "input" else 3) for r in group)
    for r in group:
        if r["repeats_ms"]:
            check(median(r["repeats_ms"]), r["ms"])
    values.update(ms=median(r["ms"] for r in group) if times else None,
                  p95_ms=np.percentile(times, 95) if times else None,
                  memory_mib=max(r["memory_mib"] for r in group) if times else None)
    for k, value in values.items():
        check(value, report["summary"][method][k])
        check(value, row[columns[k]])

pairs = read_csv(here / "配对比较汇总.csv")
details = read_csv(here / "逐图配对差值.csv")
pairs_expected = {("learned_spatial","learned_global"),("learned_spatial","learned_no_spatial"),
                  ("learned_refined","learned_spatial"),("learned_downsample","learned_spatial")}
assert len(details) == 600 and {(r["A"],r["B"],r["id"]) for r in details} == {
    (a,b,i) for a,b in pairs_expected for i in ids}
assert len(pairs) == 8 and {(r["A"],r["B"],r["metric"]) for r in pairs} == {
    (a,b,k) for a,b in pairs_expected for k in ("psnr","ssim")}
for r in details:
    for k,c in [("psnr","delta_PSNR_dB"),("ssim","delta_SSIM")]:
        check(idx[r["id"],r["A"]][k]-idx[r["id"],r["B"]][k],r[c])
for r in pairs:
    a,b,k = r["A"],r["B"],r["metric"]
    diffs = sorted((idx[i,a][k]-idx[i,b][k],i) for i in ids)
    vals = [d for d,i in diffs]
    for value,col in [(mean(vals),"mean_A_minus_B"),(median(vals),"median_A_minus_B"),
                      (len(vals),"n"),(sum(d>0 for d in vals),"positive"),(vals.count(0),"equal"),
                      (sum(d<0 for d in vals),"negative"),(vals[0],"min_delta"),(vals[-1],"max_delta")]:
        check(value,r[col])
    assert (diffs[0][1],diffs[-1][1]) == (r["min_id"],r["max_id"])
    print(a,b,k,round(mean(vals),6),r["positive"],"/",len(vals))
signs = Counter(tuple("升" if idx[i,"learned_spatial"][k]>idx[i,"learned_no_spatial"][k] else "降"
                      for k in ("psnr","ssim")) for i in ids)
directions = read_csv(here / "双表案例/150张方向统计.csv")
assert signs == {(r["PSNR"],r["SSIM"]):int(r["图数"]) for r in directions}
print("通过：输入摘要、150 × 12 逐图记录、质量与效率汇总、600 行配对差值、四组消融和方向计数。")

# 补测 LPIPS 和浏览器结果，核对原数据、论文表与网页归档使用同一数值。
published = json.loads((source / "report-lpips.json").read_text())
protocol = published["lpips_protocol"]
lpips_path = here / "LPIPS逐图.csv"
verify_hash(lpips_path, protocol["csv_sha256"])
verify_hash(source / "report.json", protocol["source_report_sha256"])
extra = read_csv(lpips_path)
scores = {(r["id"], r["method"]): float(r["lpips_squeeze_v01_4k"]) for r in extra}
assert len(extra) == len(scores) == len(idx) and set(scores) == set(idx)
assert all(0 <= v < float("inf") for v in scores.values())
assert len(published["per_image"]) == len(idx)
for r in published["per_image"]:
    check(scores[r["id"], r["method"]], r["lpips"])
for row in table:
    name = row["method"]
    value = mean(scores[i, name] for i in ids)
    check(value, row["LPIPS_squeeze_v01_mean"])
    check(value, published["summary"][name]["lpips"])

system = here.parent / "系统"
expected = {(engine, w, refine, sid, action, str(k))
            for engine in ("webgl2","cpu") for refine in ("0","1") for sid in ("945","1637","1003")
            for w in ("912","3840") for action in (("strength","export") if w=="3840" else ("strength",))
            for k in range(1,7 if action=="strength" else 4)}
first = {(e, w, "1", sid, "first_refine", "1") for e, w, _, sid, _, _ in expected}
for name, cases in [("浏览器性能.csv", expected), ("浮点缩放浏览器性能.csv", expected | first)]:
    browser = read_csv(system / name)
    assert len(browser) == len(cases)
    assert {(r["engine"],r["canvas_w"],r["refine"],r["id"],r["action"],r["repeat"]) for r in browser} == cases
    for row in browser:
        assert row["canvas_h"] == {"912":"513","3840":"2160"}[row["canvas_w"]]
        if row["action"] == "export":
            assert 0 < float(row["png_download_trigger_ms"]) <= float(row["automation_to_download_complete_ms"])
        else:
            assert 0 < float(row["pixels_ready_ms"]) <= float(row["next_frame_ms"])
print("通过：原 12 项 LPIPS 逐图/论文表/归档一致，原版 180 次与浮点缩放版 192 次浏览器采样组合齐全。")

cases = {(sid + "_uhd_ll", engine, method) for sid in ("1003", "1009", "1024")
         for engine in ("webgl2", "cpu") for method in ("learned_no_spatial", "learned_spatial", "learned_refined")}
for name in ("浮点缩放部署像素.csv", "浮点缩放部署质量.csv"):
    rows = read_csv(system / name)
    assert len(rows) == len(cases) and {(r["id"], r["engine"], r["method"]) for r in rows} == cases
    for row in rows:
        if "max_abs_8bit" in row:
            assert 0 <= float(row["mean_abs_8bit"]) <= int(row["max_abs_8bit"]) <= 1
            assert float(row["fraction_within_one"]) == 1
        else:
            source_row = idx[row["id"], row["method"]]
            for metric, column in [("psnr", "psnr_db"), ("ssim", "ssim")]:
                ref = float(row["pytorch_" + column])
                assert abs(source_row[metric] - ref) < 1e-5
                check(float(row["browser_" + column]) - ref, row["delta_" + column])
print("通过：18 组浏览器 4K 导出与 PyTorch 的通道误差、参考画质及差值。")
