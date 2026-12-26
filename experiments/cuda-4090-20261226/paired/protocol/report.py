import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, stdev
import numpy as np

root = Path('experiments')
primary = 's25-h64-r160-e18-lr0.006'
seeds = (42, 43, 44)
variants = ('global', 'spatial', 'guided')
labels = {'global':'全局', 'spatial':'固定引导', 'guided':'可学习引导', 'global_refined':'全局＋降噪',
          'spatial_refined':'固定引导＋降噪', 'guided_refined':'可学习引导＋降噪', 'flat_guide':'均值引导',
          'learned_no_spatial':'只用常规表', 'learned_downsample':'降采样后增强',
          'zeng':'Image-Adaptive 3D LUT', 'uhdfour':'UHDFour'}
metrics = ('psnr','ssim','lpips')
def read(path):
    return json.loads(path.read_text())
def write_table(filename, rows):
    if not rows: return
    dest=root/filename
    temp=dest.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(dest)

def completed():
    result=[]
    for d in sorted(root.glob('s*-h*-r*-e*-lr*')):
        if not (d/'done').exists(): continue
        size,hidden=[int(v[1:]) for v in d.name.split('-')[:2]]
        for variant in variants:
            scores=[]
            for seed in seeds:
                hist=read(d/str(seed)/(variant+'.history.json'))
                c=hist['config']
                assert len(hist['epochs'])==c['epochs'] and c['augmentation_seed']==seed
                scores.append(hist['best_val_psnr'])
            params=12*size**3+hidden*9+(4 if variant=='global' else 8)*(hidden+1)+(2785 if variant=='guided' else 0)
            result.append(dict(group=d.name,model=variant,params=params,seed42=scores[0],seed43=scores[1],seed44=scores[2],
                               mean_db=mean(scores),sd_db=stdev(scores)))
    return sorted(result,key=lambda r:-r['mean_db'])

def select(rows):
    guides=[r for r in rows if r['model']=='guided']
    eligible=[r for r in guides if r['mean_db']>=guides[0]['mean_db']-.03]
    return min(eligible,key=lambda r:(r['params'],-r['mean_db']))

def analyse():
    rows=completed()
    write_table('validation.csv',rows)
    now=datetime.now(timezone(timedelta(hours=8))).strftime('%F %T')
    lines=['# 空间引导与暗部降噪对照实验','',f'北京时间 {now} 更新。仅列入已完成的实验。','',
           'UHD-LL 近重复场景筛查划分包含 1,792 对训练图、181 对验证图和 150 对独立测试图。主组使用 25³ 的四张 LUT 基底、64 维隐藏层、160×160 训练图、18 轮、初始学习率 0.006。各组批量为 24，种子为 42、43、44。模型初始化后重设随机种子，使同一组内的数据顺序和翻转一致。','',
           '可学习引导将 64×64 RGB 缩略图平均池化至 16×16，经两层 3×3 卷积、LeakyReLU、1×1 卷积和 Sigmoid 预测融合权重，增加 2,785 个参数。降噪开关只改变查表前的暗部残差，始终使用同一套固定亮度阈值。全局＋降噪用两张相同的表隔离降噪效果，耗时包含重复查表。','',
           '## 缩略图验证','',
           's、h、r、e、lr 分别为 LUT 边长、隐藏层宽度、训练边长、轮次和初始学习率。下表为统一 160×160 验证图上各自最佳轮次的 PSNR，单位为 dB，取三次训练均值 ± 样本标准差。主组事先固定。探索组按可学习引导的验证均值选择，距最高均值不超过 0.03 dB 时优先参数更少者。测试指标不参与选型。','',
           '| 配置 | 全局 | 固定引导 | 可学习引导 | 可学习参数量 |','|---|---:|---:|---:|---:|']
    for key in dict.fromkeys(r['group'] for r in rows if r['model']=='guided'):
        s={r['model']:r for r in rows if r['group']==key}
        info=' | '.join(f"{s[v]['mean_db']:.3f} ± {s[v]['sd_db']:.3f}" for v in variants)
        lines.append(f"| {key} | {info} | {s['guided']['params']:,} |")
    if rows: lines+=['',f"当前按验证规则入选的配置为 `{select(rows)['group']}`。"]
    tests,intervals=[],[]
    manifest=read(Path('data/prepared/scenes.json'))
    scenes={p['id']:p['scene'] for p in manifest['pairs'] if p['split']=='test'}
    ids=sorted(scenes)
    index=np.unique([scenes[i] for i in ids],return_inverse=True)[1]
    counts=np.bincount(index)
    assert len(ids)==150 and len(counts)==71
    draws=np.random.default_rng(42).integers(len(counts),size=(10000,len(counts)))
    denominator=counts[draws].sum(1)
    for target in sorted((root/'4k').glob('*')):
        if not target.is_dir():continue
        group=target.name
        records={}
        for f in sorted(target.glob('*/*/report.json')):
            d=read(f)
            if d['images']!=150:continue
            assert d['resolutions']==['3840×2160']
            seed=f.parents[1].name
            arch=f.parent.name
            for key,m in d['summary'].items():
                tag={'learned_global':'global','learned_spatial':arch,'learned_refined':arch+'_refined'}.get(key,key)
                data={r['id']:r for r in d['per_image'] if r['method']==key}
                assert sorted(data)==ids
                records.setdefault(tag,{})[seed]=data
                tests.append(dict(group=group,seed=seed,method=tag,**m))
        if not records:continue
        lines+=['',f'## 原生 4K 实测 · {group}','',
                '每个种子使用 150 对原图。下表将各次运行的画质均值、单图中位耗时和 P95 分别取平均，显存取各次峰值中的最大值。耗时仅含 RTX 4090 上的增强过程。LPIPS 使用 Squeeze v0.1，数值越低越好。','',
                '| 方法 | 种子数 | PSNR | SSIM | LPIPS | 中位 ms | P95 ms | 显存 MiB |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for method in records:
            items=[r for r in tests if r['group']==group and r['method']==method]
            avgs=[mean(r[k] for r in items) for k in (*metrics,'ms','p95_ms')]
            lines.append(f"| {labels[method]} | {len(items)} | {avgs[0]:.3f} | {avgs[1]:.4f} | {avgs[2]:.4f} | {avgs[3]:.2f} | {avgs[4]:.2f} | {max(r['memory_mib'] for r in items):.1f} |")
        if group=='public':
            lines+=['','两种公开基线使用作者公开权重推理复测，未从头训练。']
            continue
        lines+=['','### 成对差值及 95% 区间','',
                '先在每张图上对两种方法共有的种子求平均差，再对 71 个场景整组有放回抽样 10,000 次，保留逐图加权。区间反映测试场景抽样波动，不包含训练过程的全部不确定性。探索组未做多重比较校正。','',
                '| 前者减后者 | 种子数 | ΔPSNR（dB） | ΔSSIM | ΔLPIPS |','|---|---:|---:|---:|---:|']
        for a,b in [('spatial','global'),('guided','spatial'),('guided','global'),('guided','flat_guide'),('guided','learned_no_spatial'),('global_refined','global'),('spatial_refined','spatial'),('guided_refined','guided'),('guided_refined','spatial_refined'),('guided_refined','global_refined'),('guided','learned_downsample')]:
            common=sorted(records.get(a,{}).keys() & records.get(b,{}).keys())
            if not common:continue
            text=[]
            for metric in metrics:
                delta=np.array([[records[a][s][i][metric]-records[b][s][i][metric] for i in ids] for s in common]).mean(0)
                lo,hi=np.percentile(np.bincount(index,weights=delta)[draws].sum(1)/denominator,[2.5,97.5])
                intervals.append(dict(group=group,a=a,b=b,seeds=','.join(common),metric=metric,delta=delta.mean(),low95=lo,high95=hi,improved=int(((delta<0) if metric=='lpips' else (delta>0)).sum())))
                text.append(f'{delta.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]')
            lines.append(f"| {labels[a]} − {labels[b]} | {len(common)} | "+' | '.join(text)+' |')
    write_table('4k_results.csv',tests)
    write_table('paired_intervals.csv',intervals)
    tmp=root/'report.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(root/'训练结论.md')
    return rows
if __name__=='__main__':analyse()

