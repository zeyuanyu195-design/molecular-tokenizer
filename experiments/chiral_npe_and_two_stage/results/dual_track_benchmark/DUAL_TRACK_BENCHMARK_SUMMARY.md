# Chiral NPE & Chiral DiT — Dual-Track Benchmark Results Summary

This directory archives the complete, three-seed (`[101, 202, 303]`) experimental records, source CSV tables, and publication figures for **Chiral NPE** (stereochemistry-preserving numbered-attachment-site NPE tokenization) and **Chiral DiT** (`15.43M`-parameter two-stage unordered motif-set diffusion + attachment-site pointer network).

---

## 1. Fair Two-Track Evaluation Protocol

To prevent conflating offline supervised conditional generation with online oracle-guided optimization, all downstream evaluations are strictly separated into two matched-budget tracks sharing the same budget parameter $N$ per task:

1. **Track 1 — Standard Conditional Generation (`0` test-time scoring-function calls, `8 models × 13 tasks = 104 cells`)**:
   - Each model is fine-tuned offline on the exact same $N$ pre-labeled molecules per task (`9:1` 2D Bemis-Murcko scaffold split, conditioned on $c = [z_{\text{score}}, -z_{\text{SA}}]$ with `15%` Classifier-Free Guidance dropout).
   - At test time, models generate molecules directly with **`0` calls** to the scoring function. Any generated molecule sharing a 2D Bemis-Murcko scaffold with the offline training set is removed, and **strict single-molecule connected validity** (no fragment-deletion salvage) is enforced before computing the `Top-10` mean score across 3 seeds.
2. **Track 2 — Matched-Budget Structure Optimization (`online calls <= N`, `11 models × 10 tasks = 110 cells`)**:
   - Every optimization method starts from the identical low-score initial seed pool (`20–32` molecules, **counted inside the total call cap $N$**) and iteratively queries the true scoring function up to a hard counter cap of **$N$ calls** (matching Track 1's offline dataset size $N$ on every shared task).

---

## 2. Module 1 & Module 2 — Tokenizer Fidelity and Controlled `~15.4M` Backbone Ablation

### 2.1 `Chiral NPE` Shuffled Stereochemical Round-Trip Fidelity (`|V| = 3,000`, `89,792` Unseen ChEMBL-35 Test Molecules)

| Tokenizer (`|V| = 3,000`) | Median / Mean Motifs per Mol | Heavy-Atom Compression | Shuffled 2D Exact (%) | Shuffled Tetrahedral Chiral Exact (`26,476` mols) | `>=3` Stereocenters (`9,687` mols) | Bridged / Spiro (`3,355` mols) | Wikipedia `Enantiopure_drug` (`26` Clinical Drugs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original NPE** (`DemoDiff` 3k, unported) | `5` / `8.15` | `3.45×` | `94.73%` | `4.20%` | `2.8%` | `1.5%` | `3 / 26 (11.5%)` |
| **Chiral NPE** (`vocab_3k.json`, numbered sites, no edge table) | `10` / `11.07` | `2.54×` | **`95.14%`** | **`95.37%` (`95.4%`)** | **`95.9%`** | **`96.4%`** | **`24 / 26 (92.3%)`** *(24/24 = 100% on carbon-chiral drugs)* |

![Chiral NPE Tokenization Walkthrough](figures/fig_chiral_npe_propranolol_tokens.png)

### 2.2 Controlled `~15.4M` Backbone Ablation (`673,006` ChEMBL-35 Train Molecules, `0` Scoring Calls)

| Model Architecture | Parameters | Unconditional Strict Connected Valid (%) | 8-Task Conditional Strict Connected Valid (%) | Clinical Chiral Core Retention (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Original Graph DiT** (Single-stage, Original NPE) | `15.03M` | `30.0%` *(100.0% largest-component)* | `36.5%` | `17.1%` |
| **Single-Stage Graph DiT + Chiral NPE** (21-class stereo half-edge) | `15.24M` | `35.8%` *(98.7% largest-component)* | `43.7%` | `63.6%` |
| **SAFE Masked Diffusion** (Parameter-matched GenMol arch) | `15.40M` | `15.0%` | `12.6%` | `0.0%` |
| **GenMol** (Official NVIDIA 1D SAFE Masked Diffusion) | `89.0M` | — | `60.3%` | `0.0%` |
| **DeFoG** (ICML 2025 2D Discrete Flow Matching) | `~15M` | — | `38.6%` | `0.0%` |
| **Chiral DiT (Ours: 11.22M Set Diffusion + 4.22M Site Pointer)** | **`15.43M`** | **`96.3%`** | **`95.8%`** | **`93.6%`** |

![Pipeline and Dual-Track Results Overview](figures/fig_pipeline_and_dual_track_overview.png)

---

## 3. Track 1 Complete Matrix — Standard Conditional Generation (`8 Models × 13 Tasks = 104 Cells`, `0` Test-Time Calls)

Source CSV: [`track1_conditional_generation_8x13.csv`](track1_conditional_generation_8x13.csv)

| Model | E1 Dextro. (`3k`) | E2 Penic. (`3k`) | E3 Dexmeth. (`3k`) | E4 Levomil. (`3k`) | E5 7EU7 (`500`) | E6 4Z2D (`500`) | Albuterol (`5k`) | Mestranol (`5k`) | BACE1 Cliff (`624`) | Quantum CD (`1k`) | Quantum CD (`200`) | 4LDE (`1k`) | 4LDE (`100`) | 13-Task Mean Rel. (%) | Strict Connected Valid (%) | Chiral Mol Share (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chiral DiT (Ours, 15.4M)** | `0.175` | **`0.241`** | **`0.277`** | `0.217` | **`8.09`** | `9.96` | **`0.244`** | `0.197` | **`6.57`** | **`168`** | **`175`** | **`9.40`** | **`9.35`** | **`97.7% (#1.46)`** | **`93.7%`** | **`31.1%`** |
| **GenMol (89M SAFE)** | `0.158` | `0.194` | `0.237` | `0.202` | `7.82` | **`10.34`** | `0.161` | `0.143` | `5.97` | `0.0` | `2.3` | `8.04` | `9.34` | `72.3% (#3.54)` | `54.1%` | `0.3%` |
| **Graph DiT + Chiral NPE (15.2M)** | `0.192` | `0.181` | `0.184` | `0.163` | `6.17` | `8.73` | `0.162` | `0.169` | `3.59` | `102` | `84` | `5.67` | `4.54` | `68.3% (#3.62)` | `42.3%` | `42.9%` |
| **Graph DiT (Original NPE, 15.0M)** | `0.128` | `0.181` | `0.204` | `0.205` | `5.70` | `6.73` | `0.162` | `0.159` | `3.11` | `21` | `0.0` | `6.81` | `2.69` | `56.9% (#4.69)` | `36.0%` | `5.5%` |
| **SAFE Diffusion (15.4M)** | `0.142` | `0.176` | `0.218` | **`0.236`** | `3.74` | `5.21` | `0.220` | **`0.205`** | `0.00` | `0.0` | `0.0` | `0.61` | `4.34` | `50.9% (#4.38)` | `11.4%` | `0.0%` |
| **DeFoG (ICML 2025)** | **`0.201`** | `0.196` | `0.215` | `0.232` | `5.07` | `7.04` | `0.179` | `0.170` | `0.00` | `0.0` | `0.0` | `0.51` | `0.60` | `50.4% (#4.46)` | `32.2%` | `0.0%` |
| **ChiDFM (Atom Chiral Flow)** | `0.122` | `0.105` | `0.115` | `0.090` | `0.00` | `0.00` | `0.105` | `0.124` | `0.00` | `24` | `47` | `0.00` | `1.40` | `26.4% (#6.69)` | `12.1%` | `32.5%` |
| **SAFE-GPT (87.3M)** | `0.132` | `0.055` | `0.120` | `0.032` | `0.00` | `0.00` | `0.161` | `0.128` | `0.00` | `0.0` | `80` | `0.00` | `0.00` | `24.5% (#7.15)` | `3.1%` | `22.7%` |

*(Natural ChEMBL-35 chiral molecule share: `29.1%`.)*

![Track 1 Complete Matrix](figures/fig_track1_complete_matrix_8x13.png)

---

## 4. Track 2 Complete Matrix — Matched-Budget Structure Optimization (`11 Models × 10 Tasks = 110 Cells`, `Calls <= N`)

Source CSV: [`track2_structure_optimization_11x10.csv`](track2_structure_optimization_11x10.csv)  
*(`*` indicates exact target clinical drug rediscovery `Top-1 = 1.000` across all 3 random seeds.)*

| Model | E1 Dextro. (`3k`) | E2 Penic. (`3k`) | E3 Dexmeth. (`3k`) | E4 Levomil. (`3k`) | E5 7EU7 (`500`) | E6 4Z2D (`500`) | Albuterol (`5k`) | Mestranol (`5k`) | Quantum CD (`200`) | 4LDE (`100`) | 10-Task Mean Rel. (%) | 10-Task Mean Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chiral DiT (Ours, 15.4M)** | **`0.531`** | **`0.742*`** | **`0.748*`** | **`0.731*`** | `9.54` | `12.02` | `0.732*` | `0.427` | `362` | `10.73` | **`94.4%`** | **`#2.10`** |
| **Saturn-Stereo** | `0.431` | `0.544` | `0.732` | `0.492` | `9.51` | `11.91` | **`0.759*`** | **`0.555`** | `343` | `10.69` | `88.5%` | `#3.00` |
| **GraphGA-Stereo** | `0.355` | `0.398` | `0.459` | `0.394` | **`9.73`** | **`12.52`** | `0.730` | `0.352` | **`458`** | `10.80` | `79.4%` | `#3.60` |
| **GEAM (ICLR 2024)** | `0.373` | `0.409` | `0.490` | `0.396` | `9.47` | `12.47` | `0.590` | `0.320` | `277` | `10.40` | `73.3%` | `#5.10` |
| **f-RAG (NeurIPS 2024)** | `0.374` | `0.373` | `0.547` | `0.335` | `9.68` | `12.08` | `0.512` | `0.352` | `281` | `10.00` | `71.9%` | `#5.10` |
| **SAFE-GPT (87.3M)** | `0.344` | `0.385` | `0.518` | `0.307` | `9.52` | `11.92` | `0.530` | `0.388` | `275` | `10.29` | `71.5%` | `#6.00` |
| **GenMol (89M SAFE)** | `0.380` | `0.431` | `0.550` | `0.467` | `9.62` | `11.93` | `0.427` | `0.330` | `0.0` | **`10.93`** | `67.7%` | `#4.50` |
| **REINVENT-Stereo (PNAS Nexus 2025)** | `0.256` | `0.300` | `0.332` | `0.342` | `9.10` | `11.43` | `0.333` | `0.261` | `262` | `10.51` | `60.9%` | `#8.60` |
| **JANUS-Stereo (PNAS Nexus 2025)** | `0.322` | `0.344` | `0.387` | `0.336` | `8.40` | `10.68` | `0.322` | `0.302` | `290` | `7.59` | `60.6%` | `#8.50` |
| **Graph DiT + Chiral NPE (15.2M)** | `0.267` | `0.309` | `0.331` | `0.305` | `9.01` | `11.37` | `0.271` | `0.258` | `271` | `9.66` | `59.1%` | `#9.70` |
| **Graph DiT (Original NPE, 15.0M)** | `0.256` | `0.323` | `0.308` | `0.297` | `9.14` | `11.32` | `0.270` | `0.297` | `185` | `9.91` | `57.8%` | `#9.80` |
| *Theoretical Achiral 2D Ceiling* | *`0.579`* | *`0.571`* | *`0.595`* | *`0.611`* | *`3D`* | *`3D`* | *`0.465`* | *`0.342`* | *`0.000`* | *`3D`* | — | — |

![Track 2 Complete Matrix](figures/fig_track2_complete_matrix_11x10.png)

---

## 5. Raw Result JSON Files in This Folder

- [`fair_comparison_full_report.json`](fair_comparison_full_report.json) — Raw 3-seed per-task metrics (`true_score_top10`, `true_score_top1`, `strict_single_valid_pct`, `chiral_mol_pct`, `unique_valid_generated`, `sa_mean`) for `fp_albuterol`, `fp_mestranol`, `stereoatlas_bace1`, `quantum_cd_n1000`, `quantum_cd_n200`, `smina_4lde_n1000`, and `smina_4lde_n100`.
- [`enantiopure_expanded_full_report.json`](enantiopure_expanded_full_report.json) — Raw 3-seed per-task metrics for `E1_dextromethorphan`, `E2_benzylpenicillin`, `E3_dexmethylphenidate`, `E4_levomilnacipran`, `E5_pdb7eu7_esketamine`, and `E6_pdb4z2d_levofloxacin`.
- [`dataset_statistics_summary.json`](dataset_statistics_summary.json) & [`enantiopure_expanded_stats_shared.json`](enantiopure_expanded_stats_shared.json) — Pretraining corpus, *StereoAtlas*, *PNAS Nexus 2025*, and Wikipedia `Enantiopure_drug` dataset statistics.
- [`audit_verification_summary.json`](audit_verification_summary.json) & [`backfill_32cells_audit_summary.json`](backfill_32cells_audit_summary.json) — Automated completeness, zero-scaffold-leakage, and call-budget audit logs.
