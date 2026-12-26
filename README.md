# LumaLUT

LumaLUT 是一个面向 4K 静态照片的本地低照度图像增强系统。浏览器负责预览、交互和原尺寸导出。Python 工具负责数据检查、自适应 3D LUT 训练和可复现评测。

## 打开工作台

macOS 可以双击 `start.command`。工作台仅依赖 Python 3 标准库，也可在项目目录运行以下命令，然后访问 [本地工作台](http://127.0.0.1:8765/)。

```bash
python3 scripts/serve_web.py
```

[工作台截图](毕业设计材料/系统/工作台.png) · [训练记录](毕业设计材料/系统/训练记录.png) · [浏览器性能与部署一致性](毕业设计材料/系统/系统设计与复现说明.md#部署画质核验)

## 项目导航

| 要做什么 | 从这里开始 |
| --- | --- |
| 修改工作台 | [页面](web/index.html) · [交互](web/js/app.js) · [增强引擎](web/js/engine.js) · [样式](web/css/) · [示例和权重](web/assets/) |
| 理解或训练模型 | [算法说明](#算法与实现) · [模型](lumalut/model.py) · [训练与数据准备](#在-gpu-服务器准备数据与训练) · [命令行入口](lumalut/__main__.py) |
| 运行检查 | [工作台验证](#工作台验证) · [检查脚本](tests/) · [工具脚本](scripts/) 中的 `measure_*` 用于测量，`publish_*` 用于发布结果 |
| 查实验结果 | [主组解读](experiments/cuda-4090-20261226/paired/主组解读.md) · [4K 数据](experiments/cuda-4090-20261226/paired/4k_results.csv) · [基线复测](#五条公开基线复测) |

### 文件放在哪里

- 根目录保留说明、启动入口和环境配置。模型与训练代码放在 `lumalut/`，检查脚本放在 `tests/`，命令脚本放在 `scripts/`，浏览器代码放在 `web/`。
- 数据集和预处理缓存放在 `data/`，第三方代码与权重放在 `.external/`。训练和评测输出按实验保存在 `experiments/`。共享实验时需单独传递 Git 忽略的模型权重、样图和日志。
- [系统说明](毕业设计材料/系统/)、[实验图表](毕业设计材料/实验整理/)和[复现记录](毕业设计材料/复现/)随代码发布。个人文稿、学校模板、论文原文和演示视频仅在本地保存。

## 工作台操作

### 使用增强工作台

1. 启动后先看到「窗边花束」的增强前后对比。花束与色卡来自 UHD-LL 官方测试集的 914、967 号 4K 图，水巷为合成低光示例。点击「导入图像」或拖入 JPG、PNG、WebP，可多选。首次成功导入后会替换示例。
2. 拖动分界线观察同一位置的前后变化。用「+」或「1:1」检查细节，可拖动画面、点击导航缩略图或聚焦预览后按方向键移动。右上角可全屏查看。
3. 默认加载场景筛查主组的种子 42，使用固定引导、100% 强度和暗部降噪。「重置」恢复这套设置。主组与探索组的固定引导、可学习引导、全局 LUT 各有独立权重，都可以开关降噪。历史版和自定义双表权重的「仅常规表」只关闭融合。
4. 点击「载入权重」可导入本地 JSON。「保存配置」记录实验组、算法、权重指纹、强度及降噪开关，自定义权重随配置保存。「读取配置」会校验 SHA-256。展开预览下的「算法检查」，可查看缩略图统计、16×16 亮度图或网络预测的融合权重，以及参与运算的 LUT 基底系数。
5. 通过左侧队列或前后箭头切换照片，可撤销最近一次移除或清空操作。「导出 PNG」保留原始尺寸，「批量导出」将同一组设置应用到整个队列并生成 ZIP。WebGL 2 不可用时自动使用 CPU。小屏幕可用左上角按钮展开侧栏。

### 用参考真值评估自己的图像

1. 在队列中选中待评估的照片，打开侧栏的「配对评估」，选择同一场景、相同尺寸且已逐像素对齐的参考图。支持完全不透明的 JPG、PNG 和 WebP。试用时可选择「窗边花束」或「色彩测试卡」，再点击「载入示例真值」。
2. 点击「开始评估」。工作台按 PNG 导出使用的增强路径处理完整图像，并在后台分别计算原图、增强图相对参考真值的 PSNR、SSIM 与 MAE。完成后可切换左侧的原图和增强图，与右侧参考图目视对照。PSNR 和 SSIM 越高、MAE 越低，表示相应指标下越接近参考图。MAE 为归一化 RGB 绝对误差，SSIM 使用 11×11 高斯窗口。任一边不足 11 像素时仍可查看另两项指标。
3. 关闭评估窗，调整强度、降噪或权重，再次评估同一配对，即可比较设置。会话为每组配对保留最近八种配置的结果。原始文件的 SHA-256 用于辨认图像，即使参考文件改名也能识别相同内容。
4. 展开「局部误差检查」，在整图上点击定位，或输入左上角的像素坐标。可选 64、128 或 256 像素边长，对照同一区域的原图、增强图、参考图与误差热图。热图使用固定色标，表示增强与参考之间三个 RGB 通道归一化绝对误差的平均值。局部 MAE、PSNR 和所选区域可随对照图一起导出为 PNG。
5. 点击「存入实验本」保留该配对已完成的配置，或点击「导出评估 CSV」。每行包含输入与参考图的名称和 SHA-256、分辨率、增强参数、权重标识、实际渲染引擎及增强前后的指标。

### 批量对照与实验复用

1. 在图像队列中打开「批量评估」，一次选入多张参考图。系统按文件主名匹配，忽略扩展名与大小写。配对表会标出重复名称、缺失参考或尺寸不符的输入。使用内置示例时，点击「载入示例真值」即可使用花束和色卡的官方参考图。
2. 输入需要比较的强度，例如 `0, 50, 100`，点击「开始扫描」。每对图像均使用当前算法、权重及降噪设置，在原始分辨率下逐档评估。按强度查看均值与完成对数，展开「逐项变化」查看每张图相对原图的变化。中途取消可保留已完成的记录，继续导出 CSV 或保存到实验本。
3. 从侧栏打开「实验本」。可按实验名或样本名搜索，查看增强前后的指标、权重版本和文件指纹，重命名或导出实验。点击记录中的「应用到工作台」可将参数用于当前队列。使用自定义权重时，若当前尚未载入相同文件，工作台会要求重新选择，并核对 SHA-256。

实验本在当前浏览器和工作台地址下保存参数与指标，刷新后仍可查阅。图像与自定义权重文件由使用者保管。更换浏览器或清理站点数据前，可导出 CSV 留档。

2026-12-12 起，工作台按离线评测的浮点抗锯齿双线性规则生成缩略图和暗部衰减底图。旧实验本中的参数仍可使用，历史评分保留原值。同一图片的复测输出可能变化，比较配置时请在同一版工作台重测。

### 检查实验结果

- **训练记录**显示已完成配置的验证曲线。拖动滑块查看同一轮的三种模型。曲线逐轮平均，表格先在每个种子内选最佳轮次，再计算均值和样本标准差。验证统一使用 160×160 图像。只有三个种子都完成 4K 测试的组才出现在 4K 报告中。
- **实验结果**默认展示 RTX 4090 在 150 张 3840×2160 测试图上的测量。主组固定引导加降噪的三种子均值为 23.425 dB、SSIM 0.8169、LPIPS 0.2358。选「种子 42 · 工作台」可对照部署权重，PSNR 为 23.309 dB。耗时只含设备内推理。基线、消融、分辨率和逐图记录均可筛选并导出，原有的 Apple MPS 结果单独归档。
- **定性对照**使用三个 UHD-LL 样本。配对实验使用种子 42 和两个公开基线的对应权重，在本机重建全图并测量 PSNR、SSIM，单图耗时取自 RTX 4090 报告。切换「原图细节」可检查同坐标的 512×320 无损裁剪。导出 PNG 保留样本、方法、取景范围和全图指标。

## 在 GPU 服务器准备数据与训练

将项目源码放到 GPU 服务器，在项目根目录使用 Python 3.11。训练脚本接受 `--device cuda`，适合将训练和评测放在服务器执行。当前随项目附带的实验使用作者提供的 960×540 版训练图，并在原始 3840×2160 测试图上评测。准备程序也支持原分辨率训练图，网络仍使用缩略图训练。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install gdown==6.5.2
```

将 [作者发布的 UHD-LL_down4](https://drive.google.com/file/d/1KnsimKvQK38qDOrF4cPLFC2-tNIy5vZ8/view) 解压至 `data/UHD-LL_down4`。评测目录 `data/UHD-LL/testing_set/input` 和 `data/UHD-LL/testing_set/gt` 存放 150 对原始 4K 图像，可用下列命令下载。数据目录和第三方权重下载均可重复执行。

```bash
mkdir -p .external data
gdown --continue 1KnsimKvQK38qDOrF4cPLFC2-tNIy5vZ8 -O .external/UHD-LL_down4.zip
unzip -q .external/UHD-LL_down4.zip 'UHD-LL_down4/*' -x '*/.DS_Store' -d data
python scripts/fetch_uhdll.py data/UHD-LL --test-only --workers 8 \
  --checkpoint .external/UHD_checkpoint.pt
```

`prepare` 检查缺失配对、尺寸和重复名称，在作者的 2,000 对训练集内按 seed 42 留出 200 对验证图，官方测试集独立保留。训练缓存保存 160×160 配对图及 64×64 输入缩略图。训练记录和验证 PSNR 最优权重保存在 `experiments/`。

**复现原划分时请注意**，原流程按 ID 随机留出验证图。核查发现 141/200 个验证输入与训练集共用参考真值。新实验还发现 26 张测试图与原训练池有高度相似的构图。下列命令复现最初的划分和内置权重，场景筛查版见[五条公开基线复测](#五条公开基线复测)。[配对数据核查](毕业设计材料/实验整理/配对数据核查/配对数据核查.md)

```bash
python -m lumalut prepare data/UHD-LL_down4 --output data/prepared/train.json \
  --dataset 'UHD-LL_down（作者发布 960×540）' --train-side 160
python -m lumalut prepare data/UHD-LL --output data/prepared/uhdll-4k.json \
  --dataset 'UHD-LL · 官方 4K 测试集' --test-only --require-4k

python -m lumalut train data/prepared/train.json --variant global \
  --device cuda --batch 24 --epochs 18 --output experiments/global.pt
python -m lumalut train data/prepared/train.json --variant spatial \
  --device cuda --batch 24 --epochs 18 --output experiments/spatial.pt
python -m lumalut export-web experiments/spatial.pt experiments/LumaLUT-UHD-LL.json
```

为 NVIDIA GPU 环境选用与驱动匹配的 PyTorch CUDA 构建。训练后将导出的 JSON 拷回本机，在工作台点击「载入权重」即可使用。`--device auto` 会依次选择 CUDA、Apple MPS、CPU。

### 可学习空间引导实验

`--variant guided` 保留双表分支，将 64×64 RGB 缩略图池化至 16×16，再由两层 3×3 卷积和一层 1×1 卷积预测融合权重。前两层各用 16 个通道和 LeakyReLU，最后用 Sigmoid。相比同规格的 `spatial` 增加 2,785 个参数。暗部降噪仍按原亮度规则单独控制。工作台可读取导出的 `lumalut-v2`，原有 `lumalut-v1` 权重继续使用固定引导。可学习版在 MPS 上走 PyTorch 查表路径，测速需与融合 Metal 路径区分。

按下文复现流程准备 `scenes.json` 和 `grouped_thumbs` 后，可在独立目录试训。

```bash
python -m lumalut train data/prepared/scenes.json --variant guided --size 25 --hidden 64 \
  --device cuda --batch 24 --epochs 18 --seed 42 --paired --output experiments/guided-trial/model.pt
python -m lumalut export-web experiments/guided-trial/model.pt experiments/guided-trial/model.json
```

[4090 配对实验记录](experiments/cuda-4090-20261226/paired/训练结论.md)使用种子 42、43、44。复现主组时按上例分别指定 `--variant global`、`spatial`、`guided`，为各次训练设置不同的输出文件。`--paired` 在模型初始化后重设训练种子，使同组不同结构的随机翻转一致。评测时 `--methods global_refined` 使用全局权重与降噪，`flat_guide` 取可学习引导图的均值，`fixed_mean` 取全尺寸固定引导融合权重的均值。详见[实验代码快照](experiments/cuda-4090-20261226/paired/protocol/)。

训练记录和 4K 报告同步到 `experiments/cuda-4090-20261226/paired/` 后，保留 4K 测试数据、两份划分清单及下文准备的 Zeng 和 UHDFour 权重与代码。在项目根目录运行 `python -m scripts.publish_paired`，再刷新工作台。脚本检查训练划分、权重、清单、各方法逐图记录及汇总，生成[配对实验清单](web/assets/paired/index.json)、浏览器权重和已完成的 4K 报告。页面读取本地快照，发布过程不修改训练目录或旧版 MPS 归档。

## 比较实验

[五基线复测](毕业设计材料/复现/五基线评测复核.md)记录了新划分、原生 4K 推理、微调和跨数据集诊断。旧版材料保留了原划分下的画质、耗时、内存和消融结论。[原划分结果复核脚本](毕业设计材料/实验整理/复核全量结果.py)

150 个低光输入对应 91 份不同真值，近重复筛查后归为 71 组。主表按输入等权平均，新区间按 71 组重采样并附 91 组结果。旧版[五组配对比较](毕业设计材料/实验整理/配对区间/配对区间分析.md)按真值分组重采样估计区间。[同坐标细节对照](毕业设计材料/实验整理/局部细节对照/局部细节分析.md)展示平坦暗区、细纹理与明暗交界处的 4K 原像素。

官方基线由固定版本的仓库和发布权重提供。UHDFour 使用 ICLR 2023 作者的 UHD 权重与网络；Zeng 基线使用其 sRGB/FiveK 权重，在 UHD-LL 上作为跨域基线。LumaLUT 的全局版是小型统计特征 MLP 与 LUT 混合，在 UHD-LL 上重新训练。三者的训练数据和网络容量存在差异。

```bash
mkdir -p .external/uhdfour-reference/src .external/zeng-srgb
curl -fL 'https://raw.githubusercontent.com/Li-Chongyi/UHDFour_code/2349d6f0526aff4c2ad9dbf168d93f928bf844f0/src/EnhanceN_arch.py' \
  -o .external/uhdfour-reference/src/EnhanceN_arch.py
for file in classifier.pth LUTs.pth; do
  curl -fL "https://raw.githubusercontent.com/HuiZeng/Image-Adaptive-3DLUT/b491f6df64a588864739a157db271e5c848e1805/pretrained_models/sRGB/$file" \
    -o ".external/zeng-srgb/$file"
done

python -m lumalut benchmark data/prepared/uhdll-4k.json --device cuda \
  --global-model experiments/global.pt --spatial-model experiments/spatial.pt \
  --reference zeng .external/zeng-srgb/classifier.pth .external/zeng-srgb/LUTs.pth \
  --reference uhdfour .external/uhdfour-reference .external/UHD_checkpoint.pt \
  --output experiments/uhdll-4k-recheck --save-samples 3
```

评测输出包括 `report.json`、逐图 `per_image.csv` 和定性样例。用 `--limit 1` 快速验证安装，用 `--device cuda` 复测 CUDA 峰值显存，用 `--tile 256` 切换到分块 PyTorch 查表。Apple MPS 默认走融合 Metal 内核。UHDFour 保留作者网络仅做设备加载兼容。Zeng 的三线性插值使用同一查表路径，保留其 LUT 轴顺序、无约束权重混合和插值刻度。完整报告包含输入清单与模型文件 SHA-256。

网页的定性对照图从已有实验输出生成。替换实验记录时可用以下命令同步缩略图、无损裁剪和指标清单。命令只读取已保存的 PNG 与报告。

```bash
python scripts/publish_comparisons.py experiments/uhdll-4k-recheck experiments/uhdll-4k-recheck/comparisons
```

| 实验 | 评测内容 |
| --- | --- |
| 固定 Gamma 与内置 LUT | 基础对照 |
| Zeng 3D LUT 与 UHDFour | 使用作者发布权重的两种基线 |
| 训练全局版与训练局部版 | 同一训练/验证划分下的整体比较 |
| 同权重关闭局部 LUT | 比较局部亮度混合的影响 |
| 局部 LUT 加暗部降噪 | 比较衰减暗部小幅细节残差的影响 |
| 960 长边增强再上采样 | 同一局部权重，比较直接 4K 和缩放路径 |

计时从输入张量已在设备上开始，每张图每种方法先预热 1 次，之后同步执行 3 次。统计单图中位数和全部重复的 P95。JPEG 解码、设备上传、编码、指标计算与显存探测独立执行。CUDA 记录 PyTorch 峰值分配。MPS 记录每 1 ms 采样的活跃张量分配增量和进程内总分配，瞬时峰值可能比采样高。PSNR 与 Gaussian SSIM 按量化后的 8 位 sRGB 图像计算。梯度 MAE 辅助反映画面细节与噪声。

### 五条公开基线复测

[实验结论与评测复核](毕业设计材料/复现/五基线评测复核.md) · [阶段对比表](毕业设计材料/实验整理/基线阶段对比.csv)

完成下方复现流程后，`python -m scripts.publish_baselines` 会生成 `毕业设计材料/实验整理/五基线4K对比总表.csv` 和 `experiments/uhdll-4k-extended/per_image.csv`。

本节对应「历史归档 · Apple MPS」。旧版原划分权重在「UHD-LL · 原划分（历史版）」中。复现历史 `scene_refined` 时，用下方流程生成并载入 `experiments/scenes/LumaLUT-Scene-42.json`，选择固定引导、100% 强度和暗部降噪。历史模型与当前 RTX 4090 主组使用不同权重。

新增 [Zero-DCE](https://github.com/Li-Chongyi/Zero-DCE) 的 Epoch99（官方实现限非商业用途）、[Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) 的 LOL-v1 和 [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet) 的 LOL-v1 无感知损失权重。三者均不在 UHD-LL 测试集上调参，不按参考图均值调整曝光。Zero-DCE 取第八次曲线输出，Retinexformer 按官方配置使用 40 个特征通道、1 个阶段和 [1, 2, 2] 个块，CIDNet 采用作者 `eval.py --lol` 的饱和度设置。

在上节准备的环境和两条基线基础上，安装额外依赖，取固定版本的推理文件和权重。已有本地文件无需重复下载。若使用 Hugging Face 镜像，下载后核对[权重摘要](毕业设计材料/实验整理/模型参数量.csv)。

```bash
pip install einops==0.8.2 huggingface-hub==2.8.0 torchvision==0.29.2 lpips==0.1.4 scikit-image==0.26.0
mkdir -p .external/Zero-DCE/Zero-DCE_code/snapshots .external/Retinexformer/basicsr/models/archs .external/HVI-CIDNet/net
for file in model.py snapshots/Epoch99.pth; do
  curl -fL "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/Zero-DCE_code/$file" -o ".external/Zero-DCE/Zero-DCE_code/$file"
done
curl -fL https://raw.githubusercontent.com/caiyuanhao1998/Retinexformer/521b0bc8010cdc967fa920f2e71cc4d2aafb1f30/basicsr/models/archs/RetinexFormer_arch.py -o .external/Retinexformer/basicsr/models/archs/RetinexFormer_arch.py
for file in CIDNet HVI_transform LCA transformer_utils; do
  curl -fL "https://raw.githubusercontent.com/Fediory/HVI-CIDNet/1a695d659ddaed807edb80c1bd435055d444b0ac/net/$file.py" -o ".external/HVI-CIDNet/net/$file.py"
done
curl -fL https://huggingface.co/CaiYuanhao/Retinexformer/resolve/69323474fda0a3448af63935f079570e69b91abb/LOL_v1.pth -o .external/LOL_v1.pth
curl -fL https://huggingface.co/Fediory/HVI-CIDNet/resolve/aaf24fc459dea516d80b224bbc0a6dfebfa60b65/weights/LOLv1/wo_perc.pth -o .external/wo_perc.pth
```

#### 复现流程

在项目根目录运行。先按上文准备原版 `train.json`、`uhdll-4k.json` 和两份原划分权重。保留原实验文件时，复用同一版本的数据与权重。换数据、代码或训练设置后请在项目副本中使用新的实验目录，避免混入既有结果。

```bash
python -m lumalut prepare data/UHD-LL_down4 --output data/prepared/grouped.json \
  --dataset 'UHD-LL down4 · 按参考图分组' --train-side 160 --seed 42 --group-by-gt
python -m scripts.prepare_scene_split
python -m scripts.fetch_lol_test
caffeinate -i bash scripts/run_baselines.sh
python -m scripts.publish_baselines
python -m scripts.compare_runs
python tests/check_benchmark_metrics.py experiments/uhdll-4k-extended 毕业设计材料/实验整理/五基线指标抽检.csv
```

- `grouped.json` 将文件完全相同的参考图放在一起。`scenes.json` 继续按 64×36 灰度图的 Pearson 相关系数 ≥ 0.99 聚合近重复场景，保留所有官方测试输入，去掉训练池与测试重合的 9 对，再去掉验证与训练重合的 18 对。它复用 `grouped_thumbs`，请一并保留。核对[逐项划分](experiments/scenes/split.csv)和[相似度](experiments/scenes/test_neighbors.csv)。
- `fetch_lol_test` 只下载 LOL-v1 eval15 和 LOL-v2 Real 的 100 对测试 PNG，使用发布仓库的 LFS SHA-256 检查交集。可设 `HF_ENDPOINT` 指向 Hugging Face 镜像。LOL-v2 Real 中 86 个输入与 LOL-v1 训练文件逐字节相同，不能拿整组分数证明 LOL-v1 权重的独立泛化。
- [运行脚本](scripts/run_baselines.sh) 在 Apple MPS 上串行执行，记录在各输出目录旁的 `.log` 中。已完成的批次跳过，未完成的评测按 `partial.json` 续跑。中断的训练从该种子第 1 轮重来。仅检查安装时可先在独立目录试下方的单张命令。
- `experiments/whole/` 保存原始 4K 输出与报告。主表将原划分、场景筛查、五种公开权重与两种微调权重分列。运行 `publish_baselines` 会核对设备、模型和清单摘要、样本覆盖与汇总结果，同步工作台的实验记录及定性对照。原 12 项结果仍在 `experiments/uhdll-4k/`。
- 所有外部模型的主表结果都使用整图。Retinexformer 的 `--retinex-ffn-rows 216` 只分行计算局部前馈层，相邻段额外读取一行上下文，注意力仍覆盖全图。`--reference-tiles` 只复查旧分块结果。`--downsample-references` 将输入缩至长边 960 像素，增强后双线性恢复到 4K，再对同一真值评分，仅作分辨率诊断。
- 场景筛查版及两项微调使用种子 42、43、44，主表固定取 42。另两次只做画质复核。发布脚本面向本机 MPS 的约定目录与测试集。其他设备可直接用 `lumalut benchmark`，测速结果应单独报告。

```bash
python -m lumalut benchmark data/prepared/uhdll-4k.json --device mps --lpips \
  --reference hvi_cidnet .external/HVI-CIDNet .external/wo_perc.pth \
  --methods hvi_cidnet --limit 1 --warmup 0 --repeats 1 --skip-memory --output experiments/check-one
```

## 算法与实现

```mermaid
flowchart LR
    F["原分辨率图像"] --> S["64×64 缩略图"]
    S --> C["8 维颜色与亮度统计"]
    C --> M["MLP 预测混合权重"]
    W["可学习 3D LUT 基底"] --> L["混合 LUT"]
    M --> L
    S --> B["16×16 局部亮度图"]
    S --> G["可学习引导网络"]
    G --> A["双表融合权重"]
    B -->|固定引导| A
    F --> D["可选暗部细节残差衰减"]
    D --> E["全分辨率三线性插值"]
    L --> E
    B --> D
    A -->|双表模式| E
    E --> O["强度混合与原尺寸输出"]
```

- **全局版**在 64×64 缩略图上提取 8 维特征，由 MLP 预测四个基底 LUT 的权重。每张图只融合一次基底，之后逐像素三线性采样。
- **双表版**在同一基底上预测常规和暗部两张 LUT。固定引导由局部亮度决定混合比例，可学习引导由卷积网络预测比例。两种模式均将 16×16 融合权重插值到原尺寸。
- **暗部降噪**将原图与四分之一边长的平滑底图相减。仅在较暗区域衰减小幅残差，保留较大边缘。关闭时可直接观察原始全分辨率查表的输出。此步骤为固定规则，无新增训练参数。
- **推理复杂度**由固定缩略图预测、LUT 融合和原图逐像素查表构成。全分辨率查表随像素数线性增长。训练使用像素 L1/MSE、LUT 平滑和通道单调性约束。
- **系统实现**使用 WebGL 2 的 3D 纹理提供实时预览，Chrome 不可用 WebGL 时使用 Canvas 2D。输入以 8 位 sRGB 为目标，导出保持像素分辨率，EXIF 与相机元数据在 PNG 编码时不写入。

## 工作台验证

服务器启动后可运行以下回归检查。脚本验证全屏与像素级预览、队列撤销、权重和配置读写、原尺寸 PNG、ZIP 完整性、实验记录筛选与导出、定性对照裁剪及移动端布局。

```bash
pip install numpy==2.4.6 Pillow==13.0.0 playwright==1.65.2
python -m playwright install chromium
python tests/check_web.py web/assets/flowers.jpg \
  --model web/assets/LumaLUT-UHD-LL.json
python tests/check_web.py web/assets/flowers.jpg --cpu \
  --model web/assets/LumaLUT-UHD-LL.json
python tests/check_paired_evaluation.py
python tests/check_paired_evaluation.py --cpu
python tests/check_notebook.py
```

使用本机 Chrome 时，可给上述界面检查添加 `--chrome "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"`。安装有该路径的 Chrome、原始 4K 数据和配对权重时，运行 `python -m tests.check_paired_deployment` 逐像素比较两条渲染路径的 PNG 与 PyTorch 输出，运行 `python scripts/measure_browser.py --paired` 单独测量工作台的预览和导出耗时。

## 参考来源

- Hui Zeng 等，Learning Image-Adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-Time。[论文](https://doi.org/10.1109/TPAMI.2020.3026740) · [官方代码和预训练权重](https://github.com/HuiZeng/Image-Adaptive-3DLUT)
- Chongyi Li 等，Embedding Fourier for Ultra-High-Definition Low-Light Image Enhancement。[ICLR 2023 论文](https://openreview.net/pdf/4e2ab7acffc377a1981d0ed5d1e4310328115c82.pdf) · [UHD-LL 项目页](https://li-chongyi.github.io/UHDFour/) · [UHDFour 官方代码和权重](https://github.com/Li-Chongyi/UHDFour_code)
