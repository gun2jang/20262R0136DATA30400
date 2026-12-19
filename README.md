# DATA304 Final Project — Review-to-Product Retrieval

The final entry point is `DATA304_Final.ipynb`. It reads the official release archive, reconstructs the historical K2 candidate set and L4 prior, and combines the selected Phase 15 O3 cross-encoder scores with the L4 prior to produce ten distinct product IDs for each test query. The default run regenerates the actual best submitted CSV byte-for-byte (public Recall@10 0.82012, as recorded).

## 1. Files

```text
DATA304_Final.ipynb       # clean, final-stage notebook
run.sh                    # execute all notebook cells from a fresh Python process
requirements.txt          # CPU / cached-score reproduction
requirements-gpu.txt      # additional local inference and training packages
artifacts/                # minimal dataset-derived artifacts (public redacted copies, see section 6)
  DATA304_Phase14_inputs.zip                 # K2/L4 candidates, L4 components, fit groups, splits
  O3_test_d30_scores.npy, O3_test_d30_progress.json
  p14_selected_large_test_scores.npy, p14_selected_large_test_progress.json
  p14_manifest.json, p14_large_done.json, p14_large_source.json
  p15_O2_fit_groups.csv, p15_O3_done.json, p15_selection.json
  explore_test_v1_manifest.json
  original_reproduction_verification.json    # expected CSV SHA-256 values
  artifact_manifest.json
legacy/
  README.md               # historical run environments and input/output paths
  00_*.ipynb ... 20_*.ipynb
project_release.zip       # original course-provided archive (unmodified)
```

The final notebook has no saved outputs or execution counts; the legacy notebooks retain their original code and have also had their outputs cleared. Do not edit the final notebook to change paths: work from the repository root. The course-provided dataset archive `project_release.zip` is included unmodified at the repository root; the notebook verifies its SHA-256 before use.

## 2. Reproduce the final submission from original score caches (recommended)

Prerequisites: Python 3.11–3.12, Linux/macOS or WSL, and the unmodified original `project_release.zip` (included in this repository). The cached-score route was tested with Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, and SciPy 1.17.0. No GPU is needed. For the notebook UI, install JupyterLab or use VS Code's Python notebook kernel in this environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The required O3 test logits and inference identity record are already included in `artifacts/`, along with the K2/L4 intermediates and the recorded original submission checksum. The actual submitted CSV is not used as a prediction input. No additional weights or GPU hardware are required for the default cached-score reproduction.

Run:

```bash
bash run.sh
```

Alternatively open `DATA304_Final.ipynb` in a fresh Python kernel with the working directory at repository root, then **Restart Kernel and Run All**. The shell script runs the same notebook cells without writing execution history into the source notebook.

Output: `outputs/o3/submission_final.csv` and `reproduction.json`. The notebook verifies dataset and artifact hashes, query and catalog order, original fit-only groups, score identity, 19,858 rows, ten unique catalog IDs per query, and the original submitted CSV checksum. Exact expected SHA-256:

```text
bd51f58fd52301cf3454dea41abfbe5dc1e68debfb3143b017d9cbbc3ef63919
```

No personal identifier is stored in this repository and none is needed to run it. If a course or Kaggle upload requires the student-ID file name, set it locally at run time only:

```bash
DATA304_STUDENT_ID=<your_student_id> bash run.sh   # writes outputs/o3/<your_student_id>_final.csv
```

The CSV content and SHA-256 are the same with or without this variable.

Best submitted specification (O3 single, `O3_d30_w0.65`, selected within its family on the tuning split):

- Reranking depth: 30 candidates in original K2 order.
- Scores: 0.35 × z(L4 aligned reciprocal-rank prior) + 0.65 × z(O3 logits).
- Query-wise z-score normalization; stable descending sort; take the top ten.
- The pre-registered Phase 15 selection was P14 (the tune Recall@10 tied); O3 was evaluated in a subsequent exploratory test inference. It achieved the highest observed public score among the submitted variants.

### Phase 14 independently verified replay

This uses only the included intermediate artifacts and original release. It produces the earlier Phase 14 submission, **not the Phase 15 ensemble**:

```bash
DATA304_VARIANT=p14 DATA304_RUN_MODE=cache bash run.sh
```

Expected SHA-256: `6f6c676c8404a28ddbdba7684a67e122264d81c7b60f5549d9d0f9d32072a724`. This exact checksum was reproduced in a fresh CPU process. Output: `outputs/p14/submission_final.csv`.

The optional recorded ensemble `DATA304_VARIANT=p14+o3 DATA304_RUN_MODE=cache bash run.sh` reconstructs the distinct P14+O3 submission; it is **not** the highest-scoring final submission.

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

Their SHA-256 values are also recorded in `artifacts/p14_large_done.json` and `artifacts/p15_O3_done.json`. They are not bundled and external download URLs have not been provided. To make checkpoint inference available to a third party, provide the trained states by an authorized external storage link and add those links here. For the included exact score-cache route, neither checkpoint is needed.

```bash
# Set CUDA_VISIBLE_DEVICES to the single allocated GPU before launching Python.
# If exactly one allocated GPU is already visible, no CUDA mask change is needed.
DATA304_RUN_MODE=checkpoint bash run.sh
```

The final O3 checkpoint alone suffices to recompute the O3 logits. The P14 logits are included for reference; the P14 checkpoint is necessary only if recomputing Phase 14 or training O3 from that historical initialization. Tokenization follows Phase 14: five balanced review segments within 253 tokens and metadata fields within 256 tokens, using fit-only token IDF for evidence windows. Each pair is scored locally in BF16, batch size 16. Pinned tokenizer/config revision: `microsoft/deberta-v3-large@71e5b576e857743818fc210401735a3d7f341ec8`. Only static model files are downloaded, never reviews or product metadata uploaded to an inference service. If the files are already cached, set `HF_HUB_OFFLINE=1`. Inference score samples may differ depending on hardware/software; always compare to the original submission.

## 4. Optional local retraining

```bash
DATA304_RUN_MODE=retrain bash run.sh
```

This regenerates Phase 14 (two epochs) and Phase 15's O3 continuation (one epoch). It uses the original fit groups and preserved O2-mined groups; the upstream K2/L4 intermediate artifacts are frozen. Both phases use listwise cross-entropy plus 0.30 weighted pairwise softplus, effective batch size eight groups of one positive and seven negatives, AdamW and 6% linear warmup, with learning rates 1e-5 and 5e-6, respectively. All Python, NumPy and Torch/CUDA seeds are fixed. Use at least 50 GiB available host RAM, 30 GiB free disk and the dedicated GPU described above. Fresh training is computationally expensive; GPU inference of 595,740 pairs per model is also expensive. Run this only on the allocated GPU with appropriate host resource safeguards.

The retraining route mirrors the original training setup but was not executed in the packaging environment (no CUDA GPU). Exact reproducibility from fresh training is not claimed. The saved historic O2 groups eliminate a separate mining run; the original mining implementation is in `legacy/20_Phase15_Final_Night.ipynb`.

## 5. Earlier experiments & data usage

See [legacy/README.md](legacy/README.md) for the notebooks and execution notes. Legacy scripts may refer to historical machine paths, model caches, or earlier checkpoints; they are not the default reproduction path. The final notebook relies on the provided dataset and included derived artifacts, rather than requiring all of those experimental runs.

The actual extra test inference launch/source is archived at `legacy/phase15_exploratory_inference/`. The score-cache identity records and the expected submission checksums are included in `artifacts/`.

The models inspected in the historical notebooks are public checkpoints with pinned revisions (Contriever-MS MARCO, MiniLM-MS MARCO, DeBERTa-v3-base and DeBERTa-v3-large). All task-specific training groups used by this final notebook are checked against the official fit split. Pretrained model cards should be reviewed against the course's Amazon-product-data restriction. The provided dataset is the only task dataset loaded by this notebook; no external LLM API calls, web data collection, or hidden test labels are used by this notebook. This statement concerns the executable code, not the complete historical development process. The assignment specifies a GPT-4o mini / 1,000-call restriction for external LLM API calls and a separate input/output record requirement for such calls; no such external calls occur in the final executable pipeline. The student should confirm any separate record/authorship requirements for interactive code assistance under the course policy; the student must review and confirm their own authorship and compliance before submitting.

## 6. Public redaction and minimized artifacts

- Personal and machine identifiers were removed before publication: the student ID (legacy notebooks use the placeholder `YOUR_STUDENT_ID`; the final notebook reads the optional `DATA304_STUDENT_ID`), GPU UUIDs, and local absolute paths. GPU safety code that queries the device at run time is unchanged.
- `artifacts/` keeps only the files the final notebook reads for the cache, checkpoint and retrain routes and for result verification. Unused historical records (exploratory submission list, checkpoint location record, environment record, token-cache records, Phase 14 selection, O1 training record, O4 metrics, O5 record, duplicate CPU reproduction record) were removed.
- `DATA304_Phase14_inputs.zip` no longer contains the unused historical Phase 14 submission CSV or the unused Phase 12 `manifest.json` / `selection.json`. All remaining members are byte-identical to the originals.
- The JSON files that had to change (`bundle_manifest.json` inside the bundle, `p14_manifest.json`, `explore_test_v1_manifest.json`, the two progress records, `p14_large_done.json`, `p15_O3_done.json`) are public redacted copies, not byte-original run records. Each carries a `public_redaction` object with the SHA-256 of the original file and the changed fields; hash references between them were updated, and the notebook verifies them.
- Logits, candidate arrays, fit groups, splits, model settings, ensemble weights and the ranking code are unchanged; the three cached-score variants still reproduce the original CSV SHA-256 values.
