# Chiral NPE & Chiral DiT: Stereochemistry-Preserving Molecular Motif Tokenization and Two-Stage Generation

Unified codebase and complete experimental records for **Chiral NPE** (`3,000`-motif Kekulized subgraph tokenization with numbered attachment sites `[*:1]..[*:d]`) and **Chiral DiT** (`15.43M`-parameter two-stage unordered motif-set masked diffusion + spanning-tree attachment-site pointer assembly), evaluated across two strictly separated fair tracks (**Track 1: Standard Conditional Generation** and **Track 2: Matched-Budget Structure Optimization**).

- **Complete Code & Dual-Track Benchmark Suite**: [`experiments/chiral_npe_and_two_stage/`](experiments/chiral_npe_and_two_stage/)
- **Audited Dual-Track Results, CSV Tables & Figures**: [`experiments/chiral_npe_and_two_stage/results/dual_track_benchmark/`](experiments/chiral_npe_and_two_stage/results/dual_track_benchmark/DUAL_TRACK_BENCHMARK_SUMMARY.md)
- **Automated Verification Tests**: [`tests/test_chiral_npe_and_chiral_dit.py`](tests/test_chiral_npe_and_chiral_dit.py)
- **Interactive Web Explorers**: [Chirality Benchmark Explorer](https://zeyuanyu195-design.github.io/molecular-tokenizer/main/chiral-npe-benchmarks/) · [Two-Stage Assembly Report](https://zeyuanyu195-design.github.io/molecular-tokenizer/main/two-stage-safe/) · [Tokenization Explorer](https://zeyuanyu195-design.github.io/molecular-tokenizer/#vocabulary-results)

---

## 1. Repository Overview & Key Components

| Component | Implementation Files | Description |
| :--- | :--- | :--- |
| **1. Tokenizer (`Chiral NPE`)** | [`codec_ported_safe.py`](experiments/chiral_npe_and_two_stage/codec_ported_safe.py)<br>[`codec_chiral_npe.py`](experiments/chiral_npe_and_two_stage/codec_chiral_npe.py)<br>[`upstream/graphbpe.py`](experiments/chiral_npe_and_two_stage/upstream/graphbpe.py) | Upfront canonical Kekulization (`Chem.Kekulize`), NPE greedy subgraph merging with binary merge-tree tracking, intrinsic local numbered attachment sites (`[*:1]..[*:d]` via `CanonicalRankAtoms`), integer bond-order prefixes (`[*:k]`, `=[*:k]`, `#[*:k]`), hierarchical merge-tree backoff, and permutation-invariant `++1` SAFE ring-closure assembly (`%(101), %(102), ...`). |
| **2. Vocabulary Construction (`|V| = 3,000`)** | [`step1_prepare_data.py`](experiments/chiral_npe_and_two_stage/step1_prepare_data.py)<br>[`vocab_3k.json`](experiments/chiral_npe_and_two_stage/vocab_3k.json)<br>[`config/`](experiments/chiral_npe_and_two_stage/config/) | Inductive two-pass vocabulary builder on the `ChEMBL-35` training split (`197` single-atom fallback templates + `2,803` multi-atom templates = `3,000` frozen motifs, including `319` explicit `@/@@` chiral templates; `100%` test coverage, median `10` / mean `11.07` motifs per molecule, `2.54×` heavy-atom compression). |
| **3. Model Architecture (`Chiral DiT`, `15.43M`)** | [`models.py`](experiments/chiral_npe_and_two_stage/models.py)<br>[`batched_inference.py`](experiments/chiral_npe_and_two_stage/batched_inference.py)<br>[`chiral_npe_models.py`](experiments/chiral_npe_and_two_stage/chiral_npe_models.py)<br>[`ablation_models.py`](experiments/chiral_npe_and_two_stage/ablation_models.py) | **Stage 1 (`11.22M`)**: 6-layer RoPE-free Transformer masked discrete diffusion over unordered motif sets (even port-parity + tree-degree closure).<br>**Stage 2 (`4.22M`)**: 5-layer pointer Transformer with 7-class 2D graph-state bias, bond-order matching, and spanning-tree-first single-molecule connectivity guarantee.<br>Includes parameter-matched (`~15.4M`) `Original Graph DiT` (`15.03M`) and `Single-Stage Graph DiT + Chiral NPE` (`15.24M`) ablations. |
| **4. Test Suites, Oracles & 12 Baselines** | [`tests/test_chiral_npe_and_chiral_dit.py`](tests/test_chiral_npe_and_chiral_dit.py)<br>[`run_module1_chiral_npe_benchmark.py`](experiments/chiral_npe_and_two_stage/run_module1_chiral_npe_benchmark.py)<br>[`run_module2_backbone_ablation_h100.py`](experiments/chiral_npe_and_two_stage/run_module2_backbone_ablation_h100.py)<br>[`run_fair_conditional_vs_optimization_h100.py`](experiments/chiral_npe_and_two_stage/run_fair_conditional_vs_optimization_h100.py)<br>[`run_enantiopure_expanded_fair_benchmark.py`](experiments/chiral_npe_and_two_stage/run_enantiopure_expanded_fair_benchmark.py)<br>[`run_backfill_32cells.py`](experiments/chiral_npe_and_two_stage/run_backfill_32cells.py) | 13 chirality-sensitive tasks across 4 modalities (Wikipedia & *PNAS Nexus 2025* clinical enantiopure drugs, *StereoAtlas 2026* `BACE1` wet-lab enantiomer cliffs, 3D `Smina` protein pockets `7EU7 / 4Z2D / 4LDE`, and Grimme `sTDA-xTB` quantum circular dichroism) evaluated against `Graph DiT`, `GenMol (89M)`, `SAFE Diffusion (15.4M)`, `SAFE-GPT (87.3M)`, `DeFoG (ICML'25)`, `ChiDFM`, `f-RAG (NeurIPS'24)`, `GEAM (ICLR'24)`, `Saturn-Stereo`, `REINVENT-Stereo`, `JANUS-Stereo`, and `GraphGA-Stereo`. |
| **5. Audited Results & Figures** | [`results/dual_track_benchmark/`](experiments/chiral_npe_and_two_stage/results/dual_track_benchmark/DUAL_TRACK_BENCHMARK_SUMMARY.md)<br>[`results/chiral_npe_first_principles/`](experiments/chiral_npe_and_two_stage/results/chiral_npe_first_principles/) | Raw 3-seed JSON outputs (`104/104` Track-1 cells + `110/110` Track-2 cells), machine-readable CSV matrices, zero-leakage audit summaries, and publication figures. |

---

## 2. Method & Experimental Highlights

### 2.1 `Chiral NPE`: Preserving Stereochemistry Without an Edge Adjacency Table

![Chiral NPE Propranolol Walkthrough](experiments/chiral_npe_and_two_stage/results/dual_track_benchmark/figures/fig_chiral_npe_propranolol_tokens_zh.png)

Original graph NPE (`DemoDiff`, `|V| = 3,000`) compresses molecules to a median of `5` (mean `8.15`) motifs, but leaves cleaved attachment sites unnumbered—causing order-shuffled tetrahedral chirality reconstruction on `26,476` unseen `ChEMBL-35` chiral test molecules to drop to **`4.2%`**.

**`Chiral NPE`** Kekulizes aromatic rings upfront so every cleaved inter-motif bond has an integer bond order (`1, 2, 3`), assigns purely intrinsic local site numbers (`[*:1], [*:2], ...`) via `CanonicalRankAtoms`, and backs off step-by-step along the NPE binary merge tree to 197 single-atom safety templates (`100%` test coverage, median `10` / mean `11.07` motifs per molecule = `2.54×` heavy-atom compression):
- **Order-shuffled tetrahedral chirality exactness**: **`95.4%`** (`95.37%` across `26,476` unseen chiral test molecules; identical to 4 decimal places before and after shuffling, proving 100% permutation invariance).
- **Complex stereochemistry**: **`95.9%`** on molecules with `>= 3` stereocenters (`n = 9,687`), **`96.4%`** on bridged/spiro chiral systems (`n = 3,355`), and **`92.3%` (`24 / 26`)** on Wikipedia `Enantiopure_drug` clinical drugs (**`24 / 24 = 100%`** across all carbon-chiral clinical drugs; only the 2 chiral sulfoxide `[S@]=O` drugs `Esomeprazole` and `Armodafinil` are outside the top-3,000 frequency budget).

### 2.2 Controlled `~15.4M` Backbone Ablation (`673,006` ChEMBL-35 Training Molecules, `0` Scoring Calls)

| Model (~15.4M Controlled Backbone) | Parameters | Strict Connected Single-Molecule Validity (8-Task Cond.) | Clinical Chiral Core Retention (`0` Calls) |
| :--- | :---: | :---: | :---: |
| `Original Graph DiT` (Single-stage, Original NPE) | `15.03M` | `36.5%` *(100.0% uncond. largest-component)* | `17.1%` |
| `Single-Stage Graph DiT + Chiral NPE` (21-class stereo half-edge) | `15.24M` | `43.7%` *(98.7% uncond. largest-component)* | `63.6%` |
| `SAFE Masked Diffusion` (Parameter-matched GenMol arch) | `15.40M` | `12.6%` | `0.0%` |
| `GenMol` (Official NVIDIA 1D SAFE Masked Diffusion) | `89.0M` | `60.3%` | `0.0%` |
| `DeFoG` (ICML 2025 2D Discrete Flow Matching) | `~15M` | `38.6%` | `0.0%` |
| **`Chiral DiT` (Ours: Two-Stage Set Diffusion + Site Pointer)** | **`15.43M`** | **`95.8%`** *(`96.3%` uncond. / `93.7%` 13-task)* | **`93.6%`** |

![End-to-End Pipeline and Dual-Track Results](experiments/chiral_npe_and_two_stage/results/dual_track_benchmark/figures/fig_pipeline_and_dual_track_overview.png)

---

### 2.3 Track 1 — Standard Conditional Generation (`8 Models × 13 Tasks = 104 Cells`, `0` Test-Time Scoring Calls)

Models are fine-tuned offline on fixed $N$ pre-labeled molecules per task (`9:1` 2D Bemis-Murcko scaffold split, $c = [z_{\text{score}}, -z_{\text{SA}}]$, 15% CFG dropout). At test time, models sample directly with **`0` calls** to the scoring function; molecules sharing any training 2D scaffold are excluded, and strict connected single-molecule validity is enforced.

| Rank | Model | 13-Task Mean Relative Top-10 (%) | Mean Rank (`#1` Wins) | 13-Task Strict Connected Valid (%) | Generated Chiral Mol Share (%) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **`Chiral DiT` (Ours, 15.4M)** | **`97.7%`** | **`#1.46` (`9 / 13` #1)** | **`93.7%`** | **`31.1%`** *(ChEMBL natural: `29.1%`)* |
| 2 | `GenMol` (89M SAFE, ICML 2025) | `72.3%` | `#3.54` (`1 / 13` #1) | `54.1%` | `0.3%` |
| 3 | `Single-Stage Graph DiT + Chiral NPE` (15.2M) | `68.3%` | `#3.62` (`0 / 13` #1) | `42.3%` | `42.9%` |
| 4 | `Original Graph DiT` (15.0M, NeurIPS 2024) | `56.9%` | `#4.69` (`0 / 13` #1) | `36.0%` | `5.5%` |
| 5 | `SAFE Masked Diffusion` (15.4M) | `50.9%` | `#4.38` (`2 / 13` #1) | `11.4%` | `0.0%` |
| 6 | `DeFoG` (ICML 2025) | `50.4%` | `#4.46` (`1 / 13` #1) | `32.2%` | `0.0%` |
| 7 | `ChiDFM` (Atom Chiral Flow) | `26.4%` | `#6.69` (`0 / 13` #1) | `12.1%` | `32.5%` |
| 8 | `SAFE-GPT` (87.3M, *Digital Discovery* 2024) | `24.5%` | `#7.15` (`0 / 13` #1) | `3.1%` | `22.7%` |

![Track 1 Complete Matrix](experiments/chiral_npe_and_two_stage/results/dual_track_benchmark/figures/fig_track1_complete_matrix_8x13.png)

---

### 2.4 Track 2 — Matched-Budget Structure Optimization (`11 Models × 10 Tasks = 110 Cells`, `Online Calls <= N`)

All 11 methods start from the identical low-score seed pool (`20–32` molecules, counted inside $N$) and query the true scoring function under a hard budget cap **`calls <= N`** (matching Track 1's $N$ on every shared task; wet-lab `BACE1` is excluded from online optimization because no analytical wet-lab oracle exists).

| Rank | Optimization / Generative Model | 10-Task Mean Relative Top-10 (%) | 10-Task Mean Rank | Exact Clinical Drug Rediscoveries (`Top-1 = 1.000`, 3/3 Seeds) |
| :---: | :--- | :---: | :---: | :---: |
| **1** | **`Chiral DiT` (Ours, 15.4M)** | **`94.4%`** | **`#2.10`** | **`4 / 6` drugs** (`Penicillin G`, `Dexmethylphenidate`, `Levomilnacipran`, `(R)-Albuterol`) |
| 2 | `Saturn-Stereo` (*Nat. Mach. Intell.* 2026 / *JACS Au* 2024) | `88.5%` | `#3.00` | `1 / 6` drugs (`(R)-Albuterol`) |
| 3 | `GraphGA-Stereo` (*Chem. Sci.* 2019 / PMO NeurIPS 2022) | `79.4%` | `#3.60` | `0 / 6` drugs |
| 4 | `GEAM` (ICLR 2024) | `73.3%` | `#5.10` | `0 / 6` drugs |
| 5 | `f-RAG` (NeurIPS 2024) | `71.9%` | `#5.10` | `0 / 6` drugs |
| 6 | `SAFE-GPT` (87.3M) | `71.5%` | `#6.00` | `0 / 6` drugs |
| 7 | `GenMol` (89M SAFE, ICML 2025) | `67.7%` | `#4.50` | `0 / 6` drugs *(capped at theoretical achiral 2D ceilings)* |
| 8 | `REINVENT-Stereo` (*PNAS Nexus* 2025) | `60.9%` | `#8.60` | `0 / 6` drugs |
| 9 | `JANUS-Stereo` (*PNAS Nexus* 2025) | `60.6%` | `#8.50` | `0 / 6` drugs |
| 10 | `Single-Stage Graph DiT + Chiral NPE` (15.2M) | `59.1%` | `#9.70` | `0 / 6` drugs |
| 11 | `Original Graph DiT` (15.0M) | `57.8%` | `#9.80` | `0 / 6` drugs |

![Track 2 Complete Matrix](experiments/chiral_npe_and_two_stage/results/dual_track_benchmark/figures/fig_track2_complete_matrix_11x10.png)

Full per-cell `Top-10` tables and CSV exports are available in [`DUAL_TRACK_BENCHMARK_SUMMARY.md`](experiments/chiral_npe_and_two_stage/results/dual_track_benchmark/DUAL_TRACK_BENCHMARK_SUMMARY.md).

---

## 3. Quick Start

```bash
# 1. Run CPU unit tests for Chiral NPE tokenization, clinical drug round-trip & dual-track JSON matrices
pytest tests/test_chiral_npe_and_chiral_dit.py -v

# 2. Build 3,000-motif Chiral NPE vocabulary from SMILES / JSONL corpus
cd experiments/chiral_npe_and_two_stage
python step1_prepare_data.py --data-path /path/to/chembl35.jsonl.gz --work-dir outputs/work_3k --vocab-budget 3000

# 3. Pretrain Stage 2 (PortPointerAssembler, 4.22M) & Stage 1 (MaskedSetDiffusion, 11.22M)
python step2_train_assembler.py --work-dir outputs/work_3k --preset base --epochs 20
python step3_train_diffusion_and_eval.py --work-dir outputs/work_3k --preset base --epochs 20
```

See [`experiments/chiral_npe_and_two_stage/README.md`](experiments/chiral_npe_and_two_stage/README.md) for full reproduction commands across Module 1, Module 2, Track 1, and Track 2.

---

<details>
<summary>Earlier tokenization studies (BRICS-SAFE, GraphBPE boundary preservation, and base SAFE package)</summary>

- Earlier within-fragment BPE and fixed-boundary GraphBPE+SAFE compression studies (`44,329` records at `16k` / `32k` budgets) remain preserved under [`experiments/tokenization/`](experiments/tokenization/), [`experiments/single_id_3k_ablation/`](experiments/single_id_3k_ablation/), and [`docs/overview.md`](docs/overview.md).
- The underlying `safe` Python package (`pip install -e .`) remains fully compatible with existing `safe.encode` / `safe.decode` APIs and test suites under [`safe/`](safe/) and [`tests/`](tests/).

</details>
