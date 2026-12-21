# 两阶段排列不变分子生成实验套件（3k 带点位 Kekulé-NPE + `++1` 指针 SAFE）

本代码包实现了**严格保留片段排列不变性（Permutation Invariance）**且**无需在扩散去噪轨迹中维护 $O(L^2)$ 稠密边表**的两阶段分子生成与评估流水线，并已内置针对小规模原型实验发现的两项核心升级：
1. **统一前置 `Kekulize=True`（与原版 DemoDiff 对齐）**：消除散装 `1.5` 级芳香键，所有跨片段断键端口严格为纯单键/双键/三键，确保同键级端口配对时化合价天然守恒。
2. **NPE 二叉合并树逐级回退（Hierarchical Merge-Tree Backoff）**：当未见多取代大片段不在 `3,000` 词表内时，沿 NPE 合并树逐级退回次级子图，避免直接碎裂为散装单原子。

---

## 一、代码包目录结构

```text
two_stage_safe_experiment/
├── README.md                         # 本使用说明
├── requirements.txt                  # Python 依赖清单（仅 torch, rdkit, numpy）
├── run_all.py                        # 跨平台一键全流程入口（支持 smoke / medium / full 三档）
├── run_server.sh                     # Linux 服务器一键运行与日志保存脚本
├── codec_ported_safe.py              # 核心编码器：Kekulize + 带点位片段规范化 + NPE 合并树回退 + ++1 SAFE 导出
├── step1_prepare_data.py             # 阶段 1：多核构建仅训练集 3k 词表、全集编码及随机洗牌往返审计
├── models.py                         # 核心模型：无位置编码 MaskedSetDiffusion（模型1）与 PortPointerAssembler（模型2）
├── step2_train_assembler.py          # 阶段 2：GPU/AMP 训练模型 2 + 未见测试集无序片段袋拼装评测
├── step3_train_diffusion_and_eval.py # 阶段 3：GPU/AMP 训练模型 1 + 从头生成（De Novo）与多片段保留补全（k=1,2,3）
├── oracles_and_mining.py             # 阶段 4 工具：离线三性质（QED / PenalizedLogP / Osimertinib MPO）打分与 3k 优势子图挖掘
├── batched_inference.py              # 阶段 4 加速：GPU 批量无序集合解锁、批量 ++1 指针组装与性质条件 CFG 模型封装
├── step4_genmol_guided_opt.py        # 阶段 4A：零样本优势子图挖掘 + 四组受控 Fragment Remasking 进化优化
├── step4b_train_cfg_models.py        # 阶段 4B：基于已有权重的性质条件 CFG 微调训练 + 条件引导多片段进化优化
├── run_genmol_server.sh              # 阶段 4 服务器一键运行脚本（支持 smoke / step4a_only / full）
├── config/
│   ├── trained-token.ring            # NPE 300 个基础环词条（5 KB）
│   └── merges.jsonl                  # NPE 2,663 条子图合并规则（125 KB）
└── upstream/
    ├── graphbpe.py                   # 原版 GraphBPE 子图切分器
    └── utils/token.py                # 分子规范化与 Kekulize 工具函数
```

---

## 二、实验数据地址与支持格式（无需重复打包）

### 1. 本机全量 894,326 分子数据源地址
在你当前电脑上，与此前所有 3k 路线完全同源的全量 ChEMBL-35 数据集位于（单文件仅 **`30.66 MB`**，可直接单独 `scp` 到服务器）：
- **Windows 路径**：
  `D:\molecule\molecular-handoff-20261129\molecular-tokenizer-20261129-part1\outputs\chembl35_new1m_le100_single_id\boundary_exact_894326\sources.jsonl.gz`

> **数据划分一致性说明**：`step1_prepare_data.py` 内部同样严格采用 `zlib.crc32(chembl_id.encode()) % 10` 进行确定性切分（`< 8` 为训练集 `714,936` 条，`== 8` 为验证集 `89,585` 条，`== 9` 为未见测试集 `89,805` 条），与此前路线 1 / 2 / 3 及原版 DemoDiff 评测集严格逐分子对齐。

### 2. 直接兼容服务器上已有的数据格式
如果服务器上已经有现成的 ChEMBL 数据文件，`--data-path` 也支持直接读取以下任意格式（支持 `.gz` 压缩）：
- **`.jsonl` / `.jsonl.gz`**：每行包含 `chembl_id`（或 `id`）和 `canonical_smiles`（或 `smiles`）；
- **`.csv` / `.csv.gz`**：表头含 `chembl_id`（或 `id`）和 `canonical_smiles`（或 `smiles`）；
- **`.smi` / `.txt`**：每行 `SMILES [可选ID]`。

---

## 三、服务器环境准备

仅依赖 `torch`（建议 GPU CUDA 版）、`rdkit`、`numpy`，无任何复杂图算子编译依赖：

```bash
# 在服务器的 conda / venv 环境中确认或安装依赖：
pip install rdkit numpy
# 若尚未安装 GPU 版 PyTorch，按服务器 CUDA 版本安装（例如 CUDA 12.x）：
# pip install torch --index-url https://download.pytorch.org/whl/cu124

# 验证服务器 GPU 可见性：
python3 -c "import torch, rdkit; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 四、服务器运行命令指南

假设你已将本文件夹与 `sources.jsonl.gz` 上传到服务器：

### 第一步：先跑 1 分钟 `smoke` 冒烟测试（强烈建议先跑一次确认环境与 GPU 正常）
```bash
cd two_stage_safe_experiment
python3 run_all.py --data-path /path/to/sources.jsonl.gz --mode smoke --work-dir outputs/smoke_check
```
- 仅抽 `2,000` 条分子跑 2 轮，1 分钟内跑通全部三步并生成 `outputs/smoke_check/master_summary.json`。

### 第二步（可选）：中等规模快速实验（`100,000` 分子，单张主流 GPU 约 20–35 分钟）
```bash
nohup bash run_server.sh /path/to/sources.jsonl.gz medium outputs/run_100k > run_100k.out 2>&1 &
tail -f outputs/run_100k/train_medium.log
```

### 第三步：全量 `894,326` 分子正式实验
```bash
nohup bash run_server.sh /path/to/sources.jsonl.gz full outputs/run_full_894k > run_full.out 2>&1 &
tail -f outputs/run_full_894k/train_full.log
```

### 快速补跑阶段 3（直接复用已有 `outputs/run_full` 的阶段 1 编码数据与阶段 2 `model2_best.pt`）
如果服务器上已经跑完阶段 1 与阶段 2，只需覆盖上传更新后的代码包，无需重跑前两步，直接执行：
```bash
nohup bash run_server.sh step3_only outputs/run_full > run_step3_only.out 2>&1 &
tail -f outputs/run_full/train_step3_only.log
```
跑完后会自动更新 `outputs/run_full/step3_e2e_report.json`、`generated_denovo.jsonl` 与总表 `master_summary.json`。

### 高级分步调参技巧（编码只需跑一次，后续调模型直接跳过阶段 1）
一旦 `step1_prepare_data.py` 跑完并生成了 `vocab_3k.json` 和 `encoded_{train,valid,test}.pkl`，后续尝试更大模型（如 `--preset large`，`512` 维 8 层）或调整训练轮数时，加上 `--skip-step1` 即可秒级直接开始 GPU 训练：

```bash
# 复用已编码好的全量数据集，直接训练 large 规格模型：
python3 run_all.py \
  --data-path /path/to/sources.jsonl.gz \
  --work-dir outputs/run_full_894k \
  --mode full \
  --preset large \
  --skip-step1
```

若需要单独精调阶段 2 或阶段 3 的超参数（如学习率、Batch Size、采样数），也可直接调用子脚本：
```bash
# 单独训练/评测模型 2（点位配对器 + ++1 SAFE）：
python3 step2_train_assembler.py --work-dir outputs/run_full_894k --preset base --epochs 25 --batch-size 256 --eval-test-samples 2000

# 单独训练/评测模型 1（集合掩码扩散）并生成 5000 条新分子：
python3 step3_train_diffusion_and_eval.py --work-dir outputs/run_full_894k --preset base --epochs 30 --batch-size 256 --num-gen 5000 --num-inpaint 500
```

---

## 五、输出结果文件与核心指标说明

运行完成后，`--work-dir` 目录下会自动产出以下文件：

1. **`master_summary.json`**：三阶段所有核心指标的总汇总文件。
2. **`vocab_3k.json`**：仅在训练集上拟合冻结的 `≤ 3,000` 顺序无关带点位 Kekulé 子图词典。
3. **`step1_codec_report.json`**：
   - `splits.test.coverage_rate`：未见测试集覆盖率；
   - `splits.test.mean_tokens`：未见测试集平均序列长度；
   - `test_roundtrip_audit.shuffled_isomeric_exact_rate`：**片段随机洗牌 + `++1` 赋号顺序随机洗牌后的严格同分异构（含手性/顺反）还原率**（直接对应老师关注的排列不变性验证）。
4. **`step2_assembler_report.json`**（给定测试集打乱后的无序片段袋，测试模型 2 拼装能力）：
   - `permutation_equivariance_max_error`：神经网络排列等变数值检验误差；
   - `safe_chemical_validity_rate` / `single_connected_molecule_rate`：组装 SAFE 的化学合法率与单分子连通率；
   - `exact_2d_reconstruction_top1_shuffled` / `exact_isomeric_reconstruction_top1_shuffled`：无序片段袋 Top-1（及 Top-8）精确还原率；
   - `five_permutation_consistency_rate`：同一分子经 5 次随机排列后的预测一致性。
5. **`step3_e2e_report.json` & `generated_denovo.jsonl`**（模型 1 + 模型 2 端到端分子生成）：
   - `de_novo`：从头生成分子的端口配平率、RDKit 化学合法率、单分子连通率、唯一率、新颖率、QED/MW/LogP 均值及与未见测试集真实分布的 1D Wasserstein 距离、生成吞吐速度（`molecules_per_second`）；
   - `inpainting_unordered_scaffold_retention`：任意保留 `k=1, 2, 3` 个多原子子图（无任何顺序限制）时的生成合法率与子结构完整保留率；
   - `generated_denovo.jsonl`：逐行保存每条新生成分子的 `safe_plusplus` 字符串、规范 SMILES 与物化性质，可直接用于后续对接 FCD / GuacaMol 或分子可视化。

---

## 六、阶段 4：GenMol 式高分优势片段挖掘与目标性质分子优化（路径 A）

在已完成阶段 1–3 的全量目录（例如服务器上的 `outputs/run_full`，内含 `vocab_3k.json`、`encoded_train.pkl`、`encoded_valid.pkl`、`model1_best.pt`、`model2_best.pt`）基础上，无需重跑分词与预训练，可直接运行三类目标性质（`qed`、`plogp_drug`、`osimertinib_mpo`）的挖掘与进化实验：

### 1. 服务器运行步骤
将新版代码包解压覆盖至服务器实验目录（不会覆盖 `outputs/` 子目录）：

```bash
cd /root/rivermind-data/two_stage_safe_experiment

# 第一步：1 分钟 GPU 冒烟测试（验证挖掘 + Step 4A 进化 + Step 4B CFG 微调全通）
bash run_genmol_server.sh outputs/run_full smoke

# 第二步（选项 A）：仅运行零样本挖掘 + 四组受控进化对照（3 性质 × 4 对照 × 3 种子 = 36 组，单卡 3090 约 25-35 分钟）
nohup bash run_genmol_server.sh outputs/run_full step4a_only > run_genmol_4a.out 2>&1 &
tail -f outputs/run_full/genmol_opt/run_genmol_step4a_only.log

# 第二步（选项 B，推荐）：一键运行完整闭环（Step 4A 零样本 36 组对照 + Step 4B 8 轮性质条件 CFG 微调与引导进化，合计约 50-65 分钟）
nohup bash run_genmol_server.sh outputs/run_full full > run_genmol_full.out 2>&1 &
tail -f outputs/run_full/genmol_opt/run_genmol_full.log
```

> 若在全新服务器上运行且尚无 `outputs/run_full`，可先用原始数据 `/root/rivermind-data/sources.jsonl.gz`（本机对应路径见上文第二节）执行 `bash run_server.sh /root/rivermind-data/sources.jsonl.gz full outputs/run_full`，再执行上述 `run_genmol_server.sh`。

### 2. 阶段 4 产出结果文件（位于 `outputs/run_full/genmol_opt/`）
运行结束后只需把 `outputs/run_full/genmol_opt/` 下的 JSON 与日志下载回本地即可：
- **`genmol_step4a_report.json`**：三类性质挖掘出的 Top-1% 富集子图清单，以及四组对照（`unconstrained` / `random_k1` / `enriched_k1` / `enriched_pair_k2`）在 3 个随机种子下的 `Top-1`、`Top-10`、`Top-100`、`AUC-Top10`、内部多样性、`SA_Score`、逐轮进化曲线及代表性新颖高分分子（含 `safe_plusplus` 与锚定片段）。
- **`genmol_step4b_cfg_report.json`**：性质条件 `CondMaskedSetDiffusion` 微调收敛曲线，以及 `cfg_enriched_k1` / `cfg_enriched_pair_k2` 的进一步提升表现。
- **`genmol_master_summary.json`**：自动合并阶段 4A 与阶段 4B 全部指标的总汇总表。
