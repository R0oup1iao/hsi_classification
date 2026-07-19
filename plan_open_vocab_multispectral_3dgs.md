# 开放词汇多光谱三维场景理解（语言嵌入 3DGS）— 科研计划 v3

> 目标：发一篇一区 SCI（目标期刊 TGRS / J-STARS / ISPRS JoP&RS）。
> 路线：用 3D Gaussian Splatting 重建"多光谱三维场景"，把 IBM MS-CLIP（一个懂多光谱的视觉-语言模型）的语言特征嵌进每个高斯，实现**用自然语言在三维场景里查询/分割任意东西**（"标出所有水体""找出这片农田"），不预定义类别、不逐像素标数据。
> 本文所有事实均于 2026-07-19 联网核实。

---

## 0. 一句话 idea（用最清楚的话说）

传统做法要么只能认"提前定好的几类"（封闭标签），要么只在**二维**图上做。我们想做的是：

1. 用多张**多光谱**照片（不同角度拍同一场景）重建出一个可任意视角观看的**三维点云（3DGS）**；
2. 把这个点云里**每一个点**都带上"语言含义"——而这个含义来自一个本来就懂多光谱的视觉-语言模型 **MS-CLIP**；
3. 于是你可以直接打字查询："把所有**水体**标出来""这片**农田**在哪"，模型在三维里给你高亮出来。

关键卖点：**不用标数据、不用定类别、还能用上多光谱里那些 RGB 看不到的材料信息**（比如不同植被/水体的光谱差异）。

---

## 1. 为什么这是个真·空位（已核实）

| 已有工作 | 做了什么 | 缺什么（我们的切口） |
|---|---|---|
| **SpectralGaussians** (ISPRS JoP&RS 2025) | 多光谱 3DGS，物理渲染逐光谱 | 语义来自**给定的分割图**，没有文本开放查询 |
| **LangSplat / LangSplatV2** (CVPR24 / NeurIPS25) | 语言嵌入 3DGS，开放词汇查询 | 全是 **RGB** 自然场景 |
| **MS-CLIP** (ECML PKDD 2025) | 多光谱视觉-语言模型，零样本分类/检索 | 只有 **2D** |
| **HyperGS / HS-GS** (CVPR25 / 2025) | 高光谱 3DGS 新视角合成 | 无语言、无开放词汇 |

结论：**没人把"3D + 多光谱 + 语言开放词汇"揉到一起**。我们的三个楔子就是差异本身——
- **3D**（不是 2D）
- **文本开放词汇**（不是给定分割图）
- **多光谱-VLM 对齐**（不是用 RGB 当代理）

---

## 2. 必读论文表（你之后认真读）

级别说明：**A=决定路线，必读**；**B=近邻/baseline/数据，要读**；**C=方法库/评测，选读**。
（3DGS 原文 Kerbl et al. 2023 你已看过，不列。）

| 级别 | 论文（简称） | 全称 / 出处 | 和我们什么关系（一句话） | 链接 |
|---|---|---|---|---|
| **A** | **MS-CLIP / Llama3-MS-CLIP** | *Beyond the Visible: Multispectral Vision-Language Learning for EO*, Marimo et al., **ECML PKDD 2025**, arXiv:2503.15969 | 我们的多光谱语言**骨干**，冻结复用；重点看它怎么把 RGB patch embedding 扩展到 12 波段 Sentinel-2、权重怎么拿 | [github.com/IBM/MS-CLIP](https://github.com/IBM/MS-CLIP) · [HF 权重](https://huggingface.co/ibm-esa-geospatial/Llama3-MS-CLIP-base) |
| **A** | **SpectralGaussians** | *Semantic, spectral 3D Gaussian Splatting for multi-spectral scene representation*, Sinha/Graf/Weinmann, **ISPRS JoP&RS 2025** (vol227, pp789-803), arXiv:2408.06975 | **最直接竞品**（多光谱 3DGS 但无语言）；学它的渲染管线、逐光谱 PBR、用的数据集，找我们的切口 | [arxiv.org/abs/2408.06975](https://arxiv.org/abs/2408.06975) |
| **A** | **LangSplat + LangSplatV2** | Li et al., **CVPR 2024 (Highlight)** + **NeurIPS 2025**, arXiv:2507.07136 | **语言嵌入 3DGS 的方法模板**（v2 用稀疏系数场，450+ FPS）；我们把里面的"RGB CLIP 特征"换成"MS-CLIP 多光谱特征" | [langsplat-v2.github.io](http://langsplat-v2.github.io/) · [arxiv.org/abs/2507.07136](https://arxiv.org/abs/2507.07136) |
| **B** | **HyperGS** | *Hyperspectral 3D Gaussian Splatting*, Thirgood et al., **CVPR 2025**, arXiv:2412.12849 | 高光谱（141 波段）3DGS 近邻；确认 HSI 路线现状，主要作对比（我们走多光谱） | [arxiv.org/abs/2412.12849](https://arxiv.org/abs/2412.12849) |
| **B** | **HS-GS** | *Hyperspectral Gaussian Splatting*, Narayanan et al., arXiv:2505.21890 | 高光谱 3DGS + 扩散去噪；wavelength encoder / KL loss 思路可借鉴 | [arxiv.org/abs/2505.21890](https://arxiv.org/abs/2505.21890) |
| **B** | **SPECIAL** | *Zero-shot Hyperspectral Image Classification With CLIP*, Pang et al., 西安交大, arXiv:2501.16222 | 2D 零样本 HSI-CLIP 分类；我们**2D 分支要 beat 它**——它把 HSI 插值成 RGB 喂 CLIP（浪费光谱），我们用原生多光谱 VLM | [github.com/LiPang/SPECIAL](https://github.com/LiPang/SPECIAL) |
| **B** | **FarSLIP** | *Discovering Effective CLIP Adaptation for Fine-Grained RS Understanding*, Li et al., 南大+TUM+HZDR, arXiv:2511.14901 | RS 开放词汇分割 SOTA，自带 MGRS-200k 数据集与 RS-OVSS benchmark；可作强 2D baseline | [github.com/NJU-LHRS/FarSLIP](https://github.com/NJU-LHRS/FarSLIP) |
| **C** | **OpenEarthSensing** | *Large-Scale Fine-Grained Open-World RS Benchmark*, Xiang et al., arXiv:2502.20668 | 189 类开放世界 RS 基准，**含 MSRGB 域**，Kaggle 可下（10GB）；2D 开放世界评测用 | [haiv-lab.github.io/OES](https://haiv-lab.github.io/OES) |
| **C** | **OpenGaussian / OpenSplat3D / OpenGS-Fusion** | 多个 RGB 开放词汇 3DGS 工作（2024-2025） | 都是 RGB 自然场景，看思路即可，不强制读 | 各项目主页 |
| **C** | **GeoRSCLIP / RS5M / SkyScript** | RS 领域 CLIP 的数据与模型基础 | 写 related work 时引用/略读 | 各 repo |

---

## 3. 三层计划：数据 / 模型 / 可视化(写作)

### 3.1 数据层

核心约束：**3DGS 必须有多视角多光谱图像**；而公开的真·多视角多光谱数据很少（已核实）。所以分四档，确定性从高到低：

- **档 1（真开源，2D 保底主线）**
  - MS-CLIP 权重：HuggingFace `ibm-esa-geospatial/Llama3-MS-CLIP-base`，Apache-2.0，**直接拿**。
  - 训练 MS-CLIP 的数据 SSL4EO-S12（百万 Sentinel-2 样本）已开源，可做下游微调/分析。
  - **OpenEarthSensing**（含 MSRGB 域，Kaggle 10GB，189 类）—— 2D 开放词汇/开放世界评测。
  - 备选 BigEarthNet-S2（大规模 Sentinel-2 分类）。
- **档 2（争取开源，3D 主攻）**
  - SpectralNeRF 数据集（合成+真实，**8 个真实 MS 波段**）、CrossSpectralNeRF（16 真实 MS + IR）—— SpectralGaussians 复用了，应能拿到。
  - SpectralGaussians 自己的合成 5 波段数据（Blender+Mitsuba）—— 论文说"计划释出"，**待确认**。
  - 注意：这些都是近距/室内场景，不是卫星视角；若单位有高分系列多航带数据更佳。
- **档 3（自建，确定性兜底 + 可发表贡献）**
  - **Blender + Mitsuba + 光谱库（USGS / ASTER）** 合成多视角多光谱 3DGS 数据。保证架构一定跑得通，且"可控多光谱 3D 基准"本身能写进论文。
- **档 4（真实采集，加分项）**
  - 西光所光谱室 / 单位条件：飞多航带、多角度多光谱（含高分系列），做真实场景验证。

> 数据底线：即使档 2/4 全拿不到，**档 1（2D 真开源）+ 档 3（合成 3D）也能保证出成果**。

### 3.2 模型层

- **骨干（冻结，省算力）**：用 **MS-CLIP image encoder**（ViT-B/16，输入 12 波段 Sentinel-2）提取多光谱视觉/语言特征；**text encoder** 把查询词变成向量。骨干不微调 → 2×4090 本地够，不碰 H100。
- **3DGS 重建**：多视角多光谱图 → 训练高斯（几何 + 每波段颜色 or 潜在光谱嵌入）。
  - *波段对齐*：若 3D 数据不是 12 波段（常见 5/8/16 波段），加一个**可学习的波段投影层**，或在合成数据里直接模拟 12 波段 Sentinel-2。
- **语言嵌入（核心创新①）**：照搬 LangSplatV2 的**稀疏系数场**思路——每个高斯存一个低维稀疏系数 + 一个全局字典（字典用 MS-CLIP 多光谱特征初始化/正则）。渲染时 splat 系数、矩阵乘字典 → 高维多光谱语言特征图。本质是把"RGB CLIP"换成"MS-CLIP 多光谱"。
- **光谱-语言联合对齐（核心创新②，护城河）**：额外约束每个高斯的光谱嵌入与 MS-CLIP 多光谱视觉特征一致，让"材料"和"词"对齐。这是相对 SpectralGaussians（只看给定分割图）和 LangSplat（只看 RGB）的**本质差异**。
- **查询**：文本 → text encoder → 与渲染出的语言特征图算余弦相似 → 三维开放词汇分割/定位。
- **2D 分支（底线，必出成果）**：MS-CLIP 直接在 OpenEarthSensing(MSRGB)/BigEarthNet-S2 上做零样本/开放词汇分类，**beat SPECIAL**（它用 RGB 插值，我们用原生多光谱）。

### 3.3 可视化与写作层

- **交互式 HTML**：three.js 渲染三维点云 + 文本框输入 → 高亮三维物体。直接给同事/审稿人看，比静态图有说服力。
- **论文图**：① 总架构图；② 定性结果（文本查询的三维分割）；③ 定量表（vs SpectralGaussians / LangSplat / SPECIAL / FarSLIP）。
- **写作**：related work 用第 1 节的"空位表"撑起动机；method 讲清两个核心创新；experiments + ablation（冻结 vs 微调、有无光谱对齐）；诚实写 limitations（数据规模、视角受限）。

---

## 4. 分工：你做 vs WB 做

| 环节 | **你做**（不可替代） | **WB 做**（我全包） |
|---|---|---|
| 路线 | 读 A 类论文，拍板架构（latent vs 逐波段；冻结 vs 微调 MS-CLIP）；定创新点措辞与切口；决定数据集优先级 | 搜/下载数据（MS-CLIP 权重、OpenEarthSensing、SpectralNeRF 等）；核实各论文事实 |
| 数据 | 与单位协调高分系列/西光所采集；最终把关数据合规 | 搭合成多光谱数据管线（Blender+Mitsuba+光谱库）；整理数据加载 |
| 模型 | 审模型设计的合理性；决定对齐损失权重等 | 写 3DGS + 语言嵌入的训练/推理代码；跑实验（2×4090） |
| 写作 | 审稿人应对；定投稿期刊；最终文字把关 | 出论文初稿、画图、做交互可视化 HTML |

---

## 5. 里程碑（一步步来，不急实验）

- **M1（现在）**：你读 A 类 3 篇定架构；WB 并行拉权重 + 核实数据 + 搭合成管线最小闭环（一个合成多光谱场景跑通 3DGS）。
- **M2**：多光谱 3DGS 重建稳定（合成数据上 PSNR/SSIM 达标）。
- **M3**：语言嵌入 + 开放词汇查询跑通（合成场景文本查询出结果）。
- **M4**：2D 分支实验，beat SPECIAL / FarSLIP（用真开源数据）。
- **M5**：接真实数据（西光所/高分）或 SpectralNeRF 等。
- **M6**：写作 + 投稿（TGRS / J-STARS / ISPRS JoP&RS）。

---

## 6. 风险与对策（均已核实）

- **多视角多光谱真数据缺失** → 合成兜底（档 3）+ 西光所采集（档 4）+ 2D 必出（档 1）。
- **波段不一致**（MS-CLIP 是 12 波段 S2，3DGS 数据常是 5/8/16 波段） → 波段对齐层，或合成时直接模拟 12 波段。
- **SpectralGaussians 数据未释出** → 用 SpectralNeRF / CrossSpectralNeRF 或自建。
- **算力** → 冻结骨干，只训语言嵌入 + 3DGS，2×4090 够；不上 H100。

---

## 7. 关键事实核查清单（来源）

- **MS-CLIP**：arXiv:2503.15969，ECML PKDD 2025；github.com/IBM/MS-CLIP；HF 权重；Apache-2.0；100 万 Sentinel-2 + Llama3 生成描述；基于 OpenCLIP B/16 扩展到多光谱，新通道零初始化。✅
- **SpectralGaussians**：arXiv:2408.06975，ISPRS JoP&RS 2025 vol227 pp789-803，DOI 10.1016/j.isprsjprs.2025.06.008，CC BY 4.0；合成 5 波段 + SpectralNeRF/CrossSpectralNeRF；语义来自给定 SAM 分割图，**无文本**。✅
- **LangSplatV2**：arXiv:2507.07136，NeurIPS 2025，450+ FPS，稀疏系数场 + 全局字典。✅
- **HyperGS**：arXiv:2412.12849，CVPR 2025，141 波段 HSI latent 3DGS，+14dB。✅
- **HS-GS**：arXiv:2505.21890，wavelength encoder + KL loss，code"发表后释出"。✅
- **SPECIAL**：arXiv:2501.16222，西安交大，零样本 HSI-CLIP（RGB 插值），code 开源。✅
- **FarSLIP**：arXiv:2511.14901，南大+TUM+HZDR，MGRS-200k，RS-OVSS SOTA，code+dataset+models 开源。✅
- **OpenEarthSensing**：arXiv:2502.20668，189 类，5 域含 MSRGB，Kaggle 10GB。✅
