# Legacy experiments

These are archived notebook sources, not the grading entry point. The root final notebook is the reproducibility entry point. Output cells, execution counters, widget state and transient notebook metadata were cleared to avoid including review text or machine/session output. Source code is preserved, except that the student ID is replaced by the placeholder `YOUR_STUDENT_ID` and machine-specific absolute paths were replaced for the public repository; the listed source-cell SHA-256 values refer to these public notebook sources; filenames have been normalized. The latest available source for each experiment was selected, and materially distinct drafts are kept. Duplicate downloaded copies are omitted.

## Historical environments

- **Colab CPU:** Python 3, NumPy, pandas, SciPy, scikit-learn, matplotlib, tqdm; mount Google Drive if using the historical path. Use the original data archive or extracted directory as specified. Exact package versions were not preserved for all early runs.
- **SageMaker L4:** JupyterLab, `conda_pytorch` / PyTorch GPU kernel, NVIDIA L4 24 GB; logged versions for executed notebooks: torch 2.10.0+cu128, transformers 4.57.6 (Python 3.10 in install logs). Root historically the SageMaker notebook working directory. Additional packages: NumPy, pandas, SciPy, scikit-learn, tqdm, matplotlib, Hugging Face libraries; see imports/install cells.
- **Vast.ai RTX 4090:** CUDA PyTorch kernel on the original instance; Phase 10 v2 logs record torch 2.14.1+cu132, transformers 4.57.6 and BF16. Subsequent notebooks expect the same workspace/previous checkpoints; Phase 13 specifies `/venv/main`. Use the assigned GPU only. Exact versions for every subsequent run were not separately verified.
- **Lab RTX 4090:** CUDA 12.6, torch 2.7.1+cu126, transformers 4.57.1 (Phase 14/15 logs); originally the isolated physical GPU 8, mapped by UUID to cuda:0. Run from the project working directory with the documented resource limits. Do not run archived GPU-specific notebooks unmodified on another shared server.

For historical reruns, restore the previous-stage outputs/checkpoints at the paths declared in the first configuration cell, use the appropriate Python kernel, and run all cells in order. When available, do a separate smoke run first and restart the kernel before full execution. Most archived intermediate files are intentionally not bundled; these experiments are retained for inspection and are not guaranteed to run in a fresh clone.

## Notebook index

### [00_EDA_TFIDF_BM25.ipynb](00_EDA_TFIDF_BM25.ipynb)
- Original: `DATA304_EDA_TFIDF_BM25 (1).ipynb`
- Environment: Colab CPU
- Purpose: EDA; TF-IDF and BM25
- Inputs: project_release.zip (or extracted folder).
- Output: `bda_final_sparse`.
- Execution: Set DATA_SOURCE and STUDENT_ID; DRY_RUN=True for a short check, False and RUN_TEST=True for full run.
- Source-cell SHA-256: `abd1b7480e276732ed42a3d99dc643be785347c89b7939147a2adb359fedace3`

### [01_Sparse_Ablation_GridSearch.ipynb](01_Sparse_Ablation_GridSearch.ipynb)
- Original: `DATA304_Sparse_Ablation_GridSearch(2).ipynb`
- Environment: Colab CPU
- Purpose: Sparse ablation; staged grid/RRF
- Inputs: project_release/ and bda_final_sparse outputs.
- Output: `bda_final_sparse_tuning_v2`.
- Execution: Set BASE_DIR/DATA_SOURCE to historical Drive paths. SMOKE=False, RUN_TEST=True.
- Source-cell SHA-256: `db0e56659f249db64436ae7919de30898e3c21ec65a3431bfe7f421da9093461`

### [02_Phase0_Category_Error_Analysis.ipynb](02_Phase0_Category_Error_Analysis.ipynb)
- Original: `DATA304_Phase0_Category_Error_Analysis (1).ipynb`
- Environment: Colab CPU
- Purpose: Category and retrieval error analysis
- Inputs: project_release/ and bda_final_sparse_tuning_v2.
- Output: `bda_final_phase0`.
- Execution: Set DATA_SOURCE/SPARSE_DIR; Run All. Diagnostic only.
- Source-cell SHA-256: `d22aab883e12d35e69dc3d1b6f1f247f740a0e1e099d2abe810614e9e28a150e`

### [03_Phase1_Dense_Retrieval.ipynb](03_Phase1_Dense_Retrieval.ipynb)
- Original: `DATA304_Phase1_Dense_Retrieval_SageMaker (2).ipynb`
- Environment: SageMaker L4
- Purpose: Frozen Contriever retrieval and sparse/dense RRF
- Inputs: project_release.zip and bda_final_sparse_tuning_v2.
- Output: `bda_final_dense_phase1/full`.
- Execution: SMOKE=False, RUN_TEST=True.
- Source-cell SHA-256: `e4a0e10e191f10d6d1f181fbb21d8ba6da22f38376ac76355de35d9d5b80f1f0`

### [04_Phase2_Contriever_Finetuning.ipynb](04_Phase2_Contriever_Finetuning.ipynb)
- Original: `DATA304_Phase2_Contriever_Finetuning_SageMaker (1).ipynb`
- Environment: SageMaker L4
- Purpose: Representation ablation; in-batch contrastive fine-tuning
- Inputs: dataset, sparse tuning outputs, Phase 1 full outputs.
- Output: `bda_final_dense_phase2/full`.
- Execution: SMOKE=False, RUN_TEST=True.
- Source-cell SHA-256: `8c27dd5a05c8552ce72980291e609f068d92fe9fbb16cbf3f6addb245b71b178`

### [05_Phase3_Hard_Negative.ipynb](05_Phase3_Hard_Negative.ipynb)
- Original: `DATA304_Phase3_Hard_Negative_SageMaker (2).ipynb`
- Environment: SageMaker L4
- Purpose: Continuation with random/category/mined hard negatives
- Inputs: dataset, sparse tuning outputs, Phase 1 and 2 full outputs/checkpoints.
- Output: `bda_final_dense_phase3/full`.
- Execution: SMOKE=False, RUN_TEST=True.
- Source-cell SHA-256: `4f5404fb0ad188dc269e4893c3e3f91e51b3e409be3d528fea05082035ae1ca6`

### [06_Phase4_CrossEncoder_Reranking.ipynb](06_Phase4_CrossEncoder_Reranking.ipynb)
- Original: `DATA304_Phase4_CrossEncoder_Reranking_SageMaker (1).ipynb`
- Environment: SageMaker L4
- Purpose: MiniLM cross-encoder pointwise BCE and hybrid rank fusion
- Inputs: dataset, sparse tuning outputs, Phase 3 run b32a4d150bce47e7.
- Output: `bda_final_phase4/full/<timestamp>`.
- Execution: SMOKE=False, RUN_TEST=True.
- Source-cell SHA-256: `cb6c0159505a8710914b75901522386f76d4366989500a94da1ca36abfe4c4fa`

### [07_Phase45_CrossEncoder_C_Series.ipynb](07_Phase45_CrossEncoder_C_Series.ipynb)
- Original: `DATA304_Phase45_CrossEncoder_C_Series_SageMaker (3).ipynb`
- Environment: SageMaker L4
- Purpose: Cross-encoder BCE/pairwise/listwise comparisons
- Inputs: dataset, sparse tuning, Phase 3 and Phase 4 run 20261214_122121.
- Output: `bda_final_phase45/full/<timestamp>`.
- Execution: SMOKE=False, RUN_TEST=True.
- Source-cell SHA-256: `ca99dc256750be16f3ddcab13950f66208025459d6d7b1541faf9f9601a16758`

### [08_Overnight_DSE.ipynb](08_Overnight_DSE.ipynb)
- Original: `DATA304_Overnight_DSE_SageMaker (2).ipynb`
- Environment: SageMaker L4
- Purpose: D/S/E: fusion, relation heads, continued dense retrieval
- Inputs: dataset, sparse tuning, Phase 3/4/4.5 (20261214_132739) caches/checkpoints.
- Output: `bda_final_overnight/full/overnight_v1`.
- Execution: SMOKE=False, RUN_TEST=True; same RUN_TAG for resume.
- Source-cell SHA-256: `99ebd5b7d246cd8cefb0151096db2b7e9b43955b848623c6aa04f7ead6471254`

### [09_Phase7_Unified_MaxSim_Aspect.ipynb](09_Phase7_Unified_MaxSim_Aspect.ipynb)
- Original: `DATA304_Phase7_Unified_MaxSim_Aspect_SageMaker (2).ipynb`
- Environment: SageMaker L4
- Purpose: Unified retriever, late interaction, aspect and MAX evidence fusion
- Inputs: dataset, sparse tuning, Phase 3/4/4.5 and overnight run outputs.
- Output: `bda_final_phase7/full/unified_v1`.
- Execution: SMOKE=False, RUN_TEST=True; same RUN_TAG for resume.
- Source-cell SHA-256: `797e9711670ec93ad1609e5c800ddf585ce2cc0b75f247db3c2a65b58e91bd4c`

### [10_Phase8_CandidateAligned_LearnedFusion.ipynb](10_Phase8_CandidateAligned_LearnedFusion.ipynb)
- Original: `DATA304_Phase8_CandidateAligned_LearnedFusion_SageMaker (1).ipynb`
- Environment: SageMaker L4
- Purpose: Candidate-aligned CE/learned evidence fusion
- Inputs: dataset, sparse tuning, Phase 3/4/4.5, Phase 7 unified_v1.
- Output: `bda_final_phase8/full/candidate_v1`.
- Execution: SMOKE=False, RUN_TEST=True.
- Source-cell SHA-256: `dc12f364a9fe08366858dcaf23d6391d3cbb91c61a84ad3729ed9a8017f378e5`

### [11_Phase9_TrainableMaxSim_FieldFusion.ipynb](11_Phase9_TrainableMaxSim_FieldFusion.ipynb)
- Original: `DATA304_Phase9_TrainableMaxSim_FieldFusion_SageMaker (4).ipynb`
- Environment: SageMaker L4
- Purpose: Trainable MaxSim, field relations, cross-validated fusion
- Inputs: dataset, sparse tuning, Phase 3/4/4.5, Phase 7/8 runs.
- Output: `bda_final_phase9/full/tokenfield_v1`.
- Execution: SMOKE=False, RUN_TEST=True.
- Source-cell SHA-256: `0688fc164aebf7b51d4b0033d1b772a4cab18ecb85ded29fc9a7b24904d26534`

### [12_Phase10_FineGrained_Reranking.ipynb](12_Phase10_FineGrained_Reranking.ipynb)
- Original: `DATA304_Phase10_FineGrained_Reranking_SageMaker.ipynb`
- Environment: SageMaker L4 (planned; no saved execution)
- Purpose: Fine-grained evidence reranking draft
- Inputs: dataset, sparse tuning, Phase 3/4/4.5/7/8/9 outputs.
- Output: `bda_final_phase10/full/finegrain_v1`.
- Execution: SMOKE=False, RUN_TEST=True. ALT_DIR optional.
- Source-cell SHA-256: `476059ef91ab4c560fe609da87b2cadd2f7e002765e9f8a0bedfeda9fbc2d8f4`

### [13_Phase10_Discriminative_Reranking.ipynb](13_Phase10_Discriminative_Reranking.ipynb)
- Original: `DATA304_Phase10_Discriminative_Reranking_SageMaker (1).ipynb`
- Environment: SageMaker L4
- Purpose: Discriminative (MiniLM/DeBERTa) reranking
- Inputs: dataset, sparse tuning, Phase 3/4/4.5/7/8/9 outputs.
- Output: `bda_final_phase10/full/discriminative_v1`.
- Execution: SMOKE=False, RUN_TEST=True.
- Source-cell SHA-256: `e2e3c6ffce2d659cf190ccac5c788b09c01a83d466959ea74d696631b1982a0a`

### [14_Phase10_J3_Vast_v1.ipynb](14_Phase10_J3_Vast_v1.ipynb)
- Original: `DATA304_Phase10_J3_Vast_4090.ipynb`
- Environment: Vast.ai RTX 4090 (initial draft)
- Purpose: Portable DeBERTa-v3-base J3 recovery
- Inputs: project_release.zip, DATA304_Phase10_Vast_inputs.zip.
- Output: `phase10_vast/full/j3_vast_v1_*`.
- Execution: SMOKE=False, RUN_TEST=True; superseded by v2.
- Source-cell SHA-256: `bfe674dc271de2ab1bed9b158c571051794ac81bbf393f012b73899fdaac8be0`

### [15_Phase10_J3_Vast_v2.ipynb](15_Phase10_J3_Vast_v2.ipynb)
- Original: `DATA304_Phase10_J3_Vast_4090(1).ipynb`
- Environment: Vast.ai RTX 4090
- Purpose: Portable fixed J3 reranking
- Inputs: project_release.zip, DATA304_Phase10_Vast_inputs.zip.
- Output: `phase10_vast/full/j3_vast_v2_safe_portable`.
- Execution: SMOKE=False, RUN_TEST=True; retain same RUN_TAG/GROUP_MODE for resume.
- Source-cell SHA-256: `ad392430bb4f2ae05993aaf0c1d7206d200df26e70cd5862f044bdf9e1aa2e97`

### [16_Phase11_J3_Wider_HardNegative.ipynb](16_Phase11_J3_Wider_HardNegative.ipynb)
- Original: `DATA304_Phase11_J3_Wider_HardNegative_Vast_4090(2).ipynb`
- Environment: Vast.ai RTX 4090
- Purpose: J3 continuation / deeper reranking; K1 and K2
- Inputs: dataset, Phase 10 bundle, phase10_vast/full/j3_vast_v2_safe_portable.
- Output: `phase11_vast/full/j3_wider_mining_v1`.
- Execution: SMOKE=False, RUN_TEST=True; original Vast working directory.
- Source-cell SHA-256: `7191331553d769930294556e6f52fb8e9ac5c73315f497dd2dedd35dd1123436`

### [17_Phase12_Evidence_DualView.ipynb](17_Phase12_Evidence_DualView.ipynb)
- Original: `DATA304_Phase12_Evidence_DualView_Vast_4090(3).ipynb`
- Environment: Vast.ai RTX 4090
- Purpose: Evidence-aware dual-view reranker; L4 mix
- Inputs: dataset, Phase 10 bundle and Phase 10/11 outputs/checkpoints.
- Output: `phase12_vast/full/evidence_dualview_v1`.
- Execution: SMOKE=False; PHASE12_RUN_TEST=1 before starting kernel for test inference.
- Source-cell SHA-256: `6eca82a4db226b6f01c34374109613ef3ff24f0de5a0faf8159313311b7ae740`

### [18_Phase13_Candidate_Evidence.ipynb](18_Phase13_Candidate_Evidence.ipynb)
- Original: `DATA304_Phase13_Candidate_Evidence_Vast_4090.ipynb`
- Environment: Vast.ai RTX 4090
- Purpose: Candidate-conditioned evidence reranking
- Inputs: dataset, Phase 10 bundle and Phase 10/11/12 outputs.
- Output: `phase13_vast/full/candidate_evidence_v1`.
- Execution: SMOKE=False; PHASE13_RUN_TEST=1 (default); validation archive available, test run not established.
- Source-cell SHA-256: `36e10c3a610fa6ef2c00035dd8320ae7d445125e2e0c2f2c8b06736f2540fe0b`

### [19_Phase14_Large_Comparative.ipynb](19_Phase14_Large_Comparative.ipynb)
- Original: `DATA304_Phase14_Large_Comparative_Lab4090.ipynb`
- Environment: Lab RTX 4090
- Purpose: Large CE, attribute expert, comparative reranker
- Inputs: project_release.zip, DATA304_Phase14_inputs.zip.
- Output: `phase14_lab/full/large_comparative_v1`.
- Execution: SMOKE=False; PHASE14_RUN_TEST=1; original GPU physical 8; adjust only to assigned GPU if running elsewhere.
- Source-cell SHA-256: `a163c920b670044955fabd666a7ae705318224131df8b59ff9a05249ec780f2a`

### [20_Phase15_Final_Night.ipynb](20_Phase15_Final_Night.ipynb)
- Original: `DATA304_Phase15_Final_Night.ipynb`
- Environment: Lab RTX 4090
- Purpose: O1 continuation; O2 mining; O3 continuation; ensemble grid
- Inputs: project_release.zip, Phase14_inputs.zip (same bundle), complete Phase14 output incl. checkpoint, token cache and phase14_hf.
- Output: `phase15_lab/full/final_night_v1`.
- Execution: SMOKE=False, PHASE15_RUN_TEST=1; GPU physical 8; actual O5 skipped test on tune tie.
- Source-cell SHA-256: `35abd9f38b7d8efa44a47c96bdf275956a30e0e98bbb22ecd1d04f3c4910c5ca`


## Actual final exploratory inference

See [phase15_exploratory_inference/README.md](phase15_exploratory_inference/README.md) for the archived source used to generate O3 scores and the exact final submission. The original fixed Phase 15 notebook retained P14, while the subsequent O3 exploratory submission was the actual highest public score.
