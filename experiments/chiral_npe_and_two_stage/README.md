# Chiral NPE & Chiral DiT — Codebase and Dual-Track Benchmark Suite

Complete implementation of **Chiral NPE** (stereochemistry-preserving numbered-attachment-site NPE molecular tokenization) and **Chiral DiT** (`15.43M`-parameter two-stage unordered motif-set masked diffusion + spanning-tree attachment-site pointer assembly), together with controlled `~15.4M` Graph DiT backbone ablations and fair dual-track evaluations across 13 chirality-sensitive drug discovery tasks and 12 external baselines.

---

## 1. Directory & Module Map

### A. Tokenizer & Vocabulary Construction (`Chiral NPE`)
- [`codec_ported_safe.py`](codec_ported_safe.py) — Core `Chiral NPE` encoder/decoder: upfront canonical Kekulization (`Chem.Kekulize(..., clearAromaticFlags=True)`), NPE greedy subgraph merging with binary merge-tree tracking, intrinsic local numbered attachment sites (`[*:1]..[*:d]` via `CanonicalRankAtoms`), integer bond-order port prefixes (`[*:k]`, `=[*:k]`, `#[*:k]`), hierarchical merge-tree backoff, and permutation-invariant `++1` SAFE ring-closure assembly (`%(101), %(102), ...`).
- [`step1_prepare_data.py`](step1_prepare_data.py) — Multi-core inductive 3,000-motif vocabulary builder on the ChEMBL-35 training split (`Pass 1a` 1-atom fallback + top-level motif counting, `Pass 1b` merge-tree intermediate sub-motif refinement, and `Pass 2` train/valid/test encoding + ordered & shuffled round-trip audit).
- [`vocab_3k.json`](vocab_3k.json) (and alias [`sc01_vocab_3k.json`](sc01_vocab_3k.json)) — Frozen 3,000-motif `Chiral NPE` dictionary (`197` single-atom fallback templates + `2,803` multi-atom templates, including `319` explicit `@/@@` chiral templates).
- [`codec_chiral_npe.py`](codec_chiral_npe.py) — Unported 3,000-motif NPE with 21-class stereochemical half-edge slots used for the single-stage `Graph DiT + Chiral NPE` ablation.
- [`config/trained-token.ring`](config/trained-token.ring) & [`config/merges.jsonl`](config/merges.jsonl) — 300 base ring vocabulary and 2,663 NPE subgraph merge rules.
- [`upstream/graphbpe.py`](upstream/graphbpe.py) & [`upstream/utils/token.py`](upstream/utils/token.py) — Base GraphBPE subgraph processor and RDKit canonicalization utilities.

### B. Model Architectures & Training (`Chiral DiT` & `~15.4M` Backbone Ablations)
- [`models.py`](models.py) — Core **`Chiral DiT` (`15.43M` = `11.22M` + `4.22M`)**:
  - **Stage 1 (`MaskedSetDiffusion`, `11,215,416` params)**: 6-layer `d=384, 8-head` RoPE-free bidirectional Transformer generating unordered motif sets in 16 denoising steps with per-bond-order even port parity and tree-degree connectivity closure.
  - **Stage 2 (`PortPointerAssembler`, `4,218,335` params)**: 5-layer `d=256, 8-head` pointer Transformer with 9 local port features, 7-class 2D graph-state relation bias, strict single/double/triple bond-order matching, and spanning-tree-first connectivity guarantee.
- [`batched_inference.py`](batched_inference.py) — `CondMaskedSetDiffusion` (AdaLN conditioning on `[z_score, -z_SA]` with 15% CFG dropout), vectorized GPU batched motif-set unmasking, and batched `++1` pointer assembly.
- [`chiral_npe_models.py`](chiral_npe_models.py) — Single-stage `Graph DiT + Chiral NPE` (`15.24M`, adding 21-class stereochemical half-edge `slot_head` + free-valence projection) and two-stage edge-DiT ablation models.
- [`ablation_models.py`](ablation_models.py) — Single-stage `Original Graph DiT` (`15.03M`, 7-layer `d=320, 8-head` 500-step cosine marginal discrete diffusion) and 2×2 orthogonal ablation models.
- [`step2_train_assembler.py`](step2_train_assembler.py), [`step3_train_diffusion_and_eval.py`](step3_train_diffusion_and_eval.py), [`step4b_train_cfg_models.py`](step4b_train_cfg_models.py), [`step4_genmol_guided_opt.py`](step4_genmol_guided_opt.py), [`run_all.py`](run_all.py) — Stage 2 pretraining, Stage 1 pretraining, conditional CFG fine-tuning, and high-score fragment guided optimization pipelines.

### C. Tasks, Oracles, External Baselines & Benchmark Runners
- **Tasks & Oracles**:
  - [`oracles_chiral_benchmarks.py`](oracles_chiral_benchmarks.py) — *PNAS Nexus 2025* chiral drug rediscovery (`(R)-Albuterol`, `Mestranol`), Grimme `sTDA-xTB` quantum circular dichroism (`Quantum CD`), and `Smina` 3D pocket docking (`4LDE`).
  - [`enantiopure_expanded_tasks_and_oracles.py`](enantiopure_expanded_tasks_and_oracles.py) — Expanded Wikipedia `Enantiopure_drug` clinical drug tasks (`E1` Dextromethorphan `3c`, `E2` Penicillin G `3c`, `E3` Dexmethylphenidate `2c`, `E4` Levomilnacipran `2c`) and stereoselective 3D co-crystal pockets (`E5` Cryo-EM NMDA `7EU7` Esketamine, `E6` X-ray DNA Gyrase `4Z2D` Levofloxacin with proper-rotation $SO(3)$ bioactive-pose alignment).
  - [`docking_oracles_3d.py`](docking_oracles_3d.py) — 17-rule `TartarusStructuralFilter` medicinal chemistry filter + stereochemistry-preserving 3D docking evaluators.
  - [`suites_3def_and_hsf.py`](suites_3def_and_hsf.py) — *StereoAtlas* (*Scientific Data* 2026) `BACE1` wet-lab enantiomeric activity-cliff evaluation (`N = 624`) and symmetric high-score fragment optimization harness.
  - [`build_fair_datasets_and_stats.py`](build_fair_datasets_and_stats.py) — Deterministic matched-budget `N` dataset builder (9:1 Bemis-Murcko scaffold split, corpus compression stats, and theoretical achiral 2D ceilings).
- **External Baselines**:
  - [`enantiopure_expanded_baselines.py`](enantiopure_expanded_baselines.py), [`module3_baselines.py`](module3_baselines.py), [`lit2026_external_models.py`](lit2026_external_models.py), [`models_3d_and_chidfm.py`](models_3d_and_chidfm.py), [`extended_3d_baselines.py`](extended_3d_baselines.py) — Implementations and adapters for `GenMol (89M)`, `SAFE Diffusion (15.4M)`, `SAFE-GPT (87.3M)`, `DeFoG (ICML 2025)`, `ChiDFM`, `SE(3)-Chiral-MiDi`, `f-RAG (NeurIPS 2024)`, `GEAM (ICLR 2024)`, `Saturn-Stereo`, `REINVENT-Stereo (PNAS Nexus 2025)`, `JANUS-Stereo (PNAS Nexus 2025)`, and `GraphGA-Stereo`.
- **Benchmark Runners & Figure Reproducers**:
  - [`run_module1_chiral_npe_benchmark.py`](run_module1_chiral_npe_benchmark.py) — Module 1 Tokenizer benchmark (`89,792` unseen ChEMBL-35 test molecules + 26 clinical enantiopure drugs).
  - [`run_module2_backbone_ablation_h100.py`](run_module2_backbone_ablation_h100.py) — Module 2 Controlled `~15.4M` backbone ablation.
  - [`run_fair_conditional_vs_optimization_h100.py`](run_fair_conditional_vs_optimization_h100.py) — Fair Track 1 & Track 2 runner on *PNAS Nexus 2025* & *StereoAtlas* tasks.
  - [`run_enantiopure_expanded_fair_benchmark.py`](run_enantiopure_expanded_fair_benchmark.py) & [`merge_and_audit_enantiopure_expanded.py`](merge_and_audit_enantiopure_expanded.py) — Fair Track 1 & Track 2 runner on expanded tasks `E1..E6`.
  - [`run_backfill_32cells.py`](run_backfill_32cells.py) & [`merge_and_audit_backfill_32cells.py`](merge_and_audit_backfill_32cells.py) — Full-matrix 32-cell backfill & audit runner (`104/104` Track-1 cells + `110/110` Track-2 cells).
  - [`plot_liugang_pipeline_and_results.py`](plot_liugang_pipeline_and_results.py) & [`export_slide9_split_matrices.py`](export_slide9_split_matrices.py) — High-resolution overview and full-matrix figure generators.

### D. Experimental Results
- [`results/dual_track_benchmark/`](results/dual_track_benchmark/DUAL_TRACK_BENCHMARK_SUMMARY.md) — **Primary audited dual-track benchmark outputs** (`104` Track-1 cells + `110` Track-2 cells), CSV tables, dataset statistics, and publication figures.
- [`results/chiral_npe_first_principles/`](results/chiral_npe_first_principles/) — Module 1 tokenizer JSON report (`89,792` unseen test molecules) and Module 2 `~15.4M` backbone ablation JSON report.

---

## 2. Quick Start & Verification

### A. Run Automated Unit & Benchmark Integrity Tests (`< 5s` on CPU)
From the repository root:
```bash
pytest tests/test_chiral_npe_and_chiral_dit.py -v
```

### B. Build `Chiral NPE` 3,000-Motif Vocabulary & Verify Shuffled Round-Trip
```bash
cd experiments/chiral_npe_and_two_stage
python step1_prepare_data.py \
  --data-path /path/to/chembl35_sources.jsonl.gz \
  --work-dir outputs/work_3k_chiral_npe \
  --vocab-budget 3000 \
  --verify-samples 5000
```

### C. Train `Chiral DiT` (`15.43M`: Stage 2 Site Pointer + Stage 1 Motif-Set Diffusion)
```bash
# Quick end-to-end smoke check (2,000 molecules, ~1 minute on 1 GPU)
python run_all.py --data-path /path/to/chembl35_sources.jsonl.gz --mode smoke --work-dir outputs/smoke_check

# Full ChEMBL-35 pretraining
python step2_train_assembler.py --work-dir outputs/work_3k_chiral_npe --preset base --epochs 20 --batch-size 256
python step3_train_diffusion_and_eval.py --work-dir outputs/work_3k_chiral_npe --preset base --epochs 20 --batch-size 256
```

### D. Reproduce Track 1 (Standard Conditional Generation) & Track 2 (Matched-Budget Optimization)
```bash
# Module 1 Tokenizer benchmark & Module 2 ~15.4M Backbone Ablation
python run_module1_chiral_npe_benchmark.py --out-dir outputs/module1_audit
python run_module2_backbone_ablation_h100.py --out-dir outputs/module2_ablation

# Dual-Track Fair Benchmarks (Track 1: 0 test-time calls; Track 2: online calls <= N)
python run_fair_conditional_vs_optimization_h100.py --out-dir outputs/fair_dual_track
python run_enantiopure_expanded_fair_benchmark.py --out-dir outputs/expanded_dual_track
python run_backfill_32cells.py --out-dir outputs/fair_dual_track

# Regenerate summary figures and full-matrix heatmaps from JSON reports
python plot_liugang_pipeline_and_results.py
python export_slide9_split_matrices.py
```
