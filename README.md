# DATA304 Final Project — Review-to-Product Retrieval

The final entry point is `DATA304_Final.ipynb`. It reads the official release archive, reconstructs the historical K2 candidate set and L4 prior, and combines the Phase 14 and Phase 15 cross-encoder scores to produce ten distinct product IDs for each test query.

## 1. Files

```text
DATA304_Final.ipynb       # clean, final-stage notebook
run.sh                    # execute all notebook cells from a fresh Python process
requirements.txt          # CPU / cached-score reproduction
requirements-gpu.txt      # additional local inference and training packages
artifacts/                # preserved, dataset-derived intermediate artifacts
  DATA304_Phase14_inputs.zip
  p14_*.json / p14_*.npy
  p15_*.json / p15_*.csv
  artifact_manifest.json
legacy/
  README.md               # historical run environments and input/output paths
  00_*.ipynb ... 20_*.ipynb
project_release.zip       # add the original course-provided archive here
```

The final notebook has no saved outputs or execution counts; the legacy notebooks retain their original code and have also had their outputs cleared. Do not edit the final notebook to change paths: work from the repository root. The provided dataset archive is intentionally not included in this package.

## 2. Reproduce the final submission from original score caches (recommended)

Prerequisites: Python 3.11–3.12, Linux/macOS or WSL, and the unmodified original `project_release.zip`. The cached-score route was tested with Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, and SciPy 1.17.0. No GPU is needed. For the notebook UI, install JupyterLab or use VS Code's Python notebook kernel in this environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the following original Phase 15 artifacts in `artifacts/`:

- `O3_test_d30_scores.npy`: original float32 logits with shape (19858, 30), aligned with the first 30 **K2** candidates, not with the L4 ranking.
- `O3_test_d30_progress.json`: matching inference identity and committed count (595740).
- `reference_p14_o3.csv`: exact CSV submitted to Kaggle, renamed for comparison. The notebook does not use it to produce predictions.

**Status:** The archived Phase 15 run retained Phase 14 rather than running test inference because Tune Recall@10 tied. The required O3 test logits and original P14+O3 submission CSV were not included in that archive. The default P14+O3 specification is the Phase 15 recorded best-overall tune-grid configuration; the actual submitted configuration must still be confirmed. Add the original missing artifacts before submission and verify the SHA-256 match. Do not substitute the Phase 14 submission as the Phase 15 result.

Then run:

```bash
bash run.sh
```

Alternatively open `DATA304_Final.ipynb` in a fresh Python kernel with the working directory at repository root, then **Restart Kernel and Run All**. The shell script runs the same notebook cells without writing execution history into the source notebook.

Output: `outputs/p14_o3/2021320311_final.csv` and `reproduction.json`. The notebook verifies dataset and artifact hashes, query and catalog order, original fit-only groups, score identity, 19,858 rows, ten unique catalog IDs per query, and the actual reference CSV if it is supplied. A successful exact match reports `matches_reference_bytes: true`.

Default ensemble (from the archived Phase 15 grid; confirm against the actual Kaggle submission):

- Reranking depth: 30 candidates in original K2 order.
- Scores: 0.20 × z(L4 aligned reciprocal-rank prior) + 0.2667 × z(P14 logits) + 0.5333 × z(O3 logits).
- Query-wise z-score normalization; stable descending sort; take the top ten.

### Phase 14 independently verified replay

This uses only the included intermediate artifacts and original release. It produces the earlier Phase 14 submission, **not the Phase 15 ensemble**:

```bash
DATA304_VARIANT=p14 DATA304_RUN_MODE=cache bash run.sh
```

Expected SHA-256: `6f6c676c8404a28ddbdba7684a67e122264d81c7b60f5549d9d0f9d32072a724`. This exact checksum was reproduced in a fresh CPU process. Output: `outputs/p14/2021320311_final.csv`.

If the actual best submission was P14+O1 rather than P14+O3, set `DATA304_VARIANT=p14+o1` and provide the equivalent `O1_test_d30_scores.npy`, `O1_test_d30_progress.json`, and `reference_p14_o1.csv`. This uses the recorded P14+O1 family-best weights (0.4333 and 0.2167, L4 0.35); verify the exact historical spec before using it.

## 3. Local neural model inference (optional)

Original Phase 14/15 environment: Linux, RTX 4090 24 GiB, torch 2.7.1+cu126, CUDA 12.6, transformers 4.57.1, BF16. Expose exactly one **allocated** GPU. Never use another user's GPU. Install the pinned Torch build and GPU requirements:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-gpu.txt
```

The original trained states may be stored externally due to size. Put them in `artifacts/checkpoints/` (do not commit large weights directly):

| Artifact | SHA-256 |
|---|---|
| `large_ep2.pt` | `132451834a7c3e60aa37aa6554da4d61973bc7fb4e4ce51e3ac5855cccd06cc8` |
| `O3_final.pt` | `6247689510d66083570db72b2eec8a577c977c1c3a529fec5102a3ffafe73a5a` |

Original weights are not bundled and their download URLs have not been provided. If distributing the checkpoint route, publish the saved states at an authorized accessible external storage location and add the actual download links. For the included score-cache route, neither checkpoint is needed.

```bash
# Set CUDA_VISIBLE_DEVICES to the single allocated GPU before launching Python.
# If exactly one allocated GPU is already visible, no CUDA mask change is needed.
DATA304_RUN_MODE=checkpoint bash run.sh
```

The P14 logits are included; if `large_ep2.pt` is present the notebook can recompute them. The O3 checkpoint is required for O3 inference if its scores are absent. Tokenization follows Phase 14: five balanced review segments within 253 tokens and metadata fields within 256 tokens, using fit-only token IDF for evidence windows. Each pair is scored locally in BF16, batch size 16. Pinned tokenizer/config revision: `microsoft/deberta-v3-large@71e5b576e857743818fc210401735a3d7f341ec8`. Only static model files are downloaded, never reviews or product metadata uploaded to an inference service. If the files are already cached, set `HF_HUB_OFFLINE=1`. Inference score samples may differ depending on hardware/software; always compare to the original submission.

## 4. Optional local retraining

```bash
DATA304_RUN_MODE=retrain bash run.sh
```

This regenerates Phase 14 (two epochs) and Phase 15's selected continuation (one epoch). It uses the original fit groups and preserved O2-mined groups; the upstream K2/L4 intermediate artifacts are frozen. Both phases use listwise cross-entropy plus 0.30 weighted pairwise softplus, effective batch size eight groups of one positive and seven negatives, AdamW and 6% linear warmup, with learning rates 1e-5 and 5e-6, respectively. All Python, NumPy and Torch/CUDA seeds are fixed. Use at least 50 GiB available host RAM, 30 GiB free disk and the dedicated GPU described above. Fresh training is computationally expensive; GPU inference of 595,740 pairs per model is also expensive. Run this only on the allocated GPU with appropriate host resource safeguards.

The retraining route mirrors the original training setup but was not executed in the packaging environment (no CUDA GPU). Exact reproducibility from fresh training is not claimed. The saved historic O2 groups eliminate a separate mining run; the original mining implementation is in `legacy/20_Phase15_Final_Night.ipynb`.

## 5. Earlier experiments & data usage

See [legacy/README.md](legacy/README.md) for the notebooks and execution notes. Legacy scripts may refer to historical machine paths, model caches, or earlier checkpoints; they are not the default reproduction path. The final notebook relies on the provided dataset and included derived artifacts, rather than requiring all of those experimental runs.

The models inspected in the historical notebooks are public checkpoints with pinned revisions (Contriever-MS MARCO, MiniLM-MS MARCO, DeBERTa-v3-base and DeBERTa-v3-large). All task-specific training groups used by this final notebook are checked against the official fit split. Pretrained model cards should be reviewed against the course's Amazon-product-data restriction. The provided dataset is the only task dataset loaded by this notebook; no external LLM API calls, web data collection, or hidden test labels are used by this notebook. This statement concerns the executable code, not the complete historical development process. LLM prompts and outputs associated with permitted LLM use must be separately retained and submitted as required by the course policy; the student must review and confirm their own authorship and compliance before submitting.
