# Parameter-Efficient Multimodal Emotion Recognition

**An Accuracy–Complexity Trade-off Analysis of Audio-Visual Fusion**

B.Sc. Engineering thesis, Department of Computer Science & Engineering,
Rajshahi University of Engineering & Technology (RUET).

- **Author:** Md. Nazim Uddin Alam Thepo (Roll 2003099)
- **Supervisor:** Shyla Afroge, Associate Professor, Dept. of CSE, RUET

This repository contains the code, executed notebooks, per-fold results and additional experiments for the thesis.
The notebooks are kept exactly as they were run, with their outputs, so that every value and figure reported in the
thesis can be traced to the cell that produced it.

**Documents**

- [Final thesis book (PDF)](docs/Thesis_Book_2003099.pdf)
- [Final review report: review comments, revisions and additional experiments (PDF)](docs/Final_Review_Report_Revisions.pdf)
- [Journal paper manuscript (PDF)](docs/Journal_Paper_2003099.pdf)

---

## 1. Overview

The proposed model recognises emotion from a short audio-visual clip using two lightweight branches and late fusion:

| Component | Architecture | Output | Trainable parameters |
|---|---|---|---|
| Visual branch | ResNet18 + BiGRU over 6 face frames | 256-d embedding | 11.67M |
| Audio branch | EfficientNet-B0 + BiGRU over the log-mel spectrogram | 384-d embedding | 5.71M |
| Fusion head | Concatenation + MLP classifier | class scores | 0.08M |
| **Total** | | | **17.46M** |

Both backbones are first trained with the pretrained layers frozen, and are then fine-tuned jointly on the fusion
loss. The checkpoint is selected with a gap-aware criterion, `val_auc − penalty · |val_loss − train_loss|`, which
penalises overfitting. RAVDESS is evaluated with actor-independent 6-fold cross-validation, where each fold holds out
4 actors.

## 2. Main results

| Dataset | Protocol | Accuracy | AUC |
|---|---|---|---|
| RAVDESS, 7 classes | actor-based 6-fold CV | **0.7939 ± 0.0147** | **0.9722** |
| RAVDESS, 8 classes (pitch-fused audio) | actor-based 6-fold CV | 0.7438 ± 0.0232 | 0.9670 |
| CREMA-D, 6 classes | single actor-disjoint split | **0.8225** | **0.9700** |

Unimodal branches on RAVDESS (7 classes): visual only 0.6339 ± 0.0834 (AUC 0.9168), audio only 0.5915 ± 0.0463
(AUC 0.8924). Fusion is therefore 16–20 points more accurate than either branch alone.

With its 17.46M parameters, the proposed model has at least 68.9% fewer parameters than the verified lower bound of
the base paper's architecture (Mocanu et al., 2023: ≥ 56.24M). The full analysis is given in Chapter 4 of the thesis.

## 3. Repository structure

```
docs/             final thesis book, final review report and journal manuscript (PDF)
notebooks/
  01_data_preparation/        modality separation, face-frame extraction, audio extraction, metadata
  02_unimodal_training/       visual branch, audio branches (scratch CRNN, EfficientNet-B0, Wav2Vec2)
  03_fusion_training_ravdess/ fusion variants; 03_..._joint_PROPOSED.ipynb is the proposed model
  04_crema_d_validation/      the same pipeline retrained on CREMA-D
  05_ravdess_8class/          8-class RAVDESS extension (neutral restored), audio feature variants
experiments/
  unseen_emotion/                 Experiment 1: response of the 7-class model to the never-seen "neutral" class
  cross_dataset_zeroshot_6class/  Experiment 2: train on RAVDESS (6 shared classes), test zero-shot on CREMA-D
  preprocessing_analysis/         Experiment 3: normalisation range and attention-mask analysis
  additional_experiments_report/  builds the PDF report of Experiments 1–3 (PDF included)
results/          per-fold metrics (fold_results.jsonl), test summaries and figures for every model
data_splits/      actor-based split files for RAVDESS 7-class and 8-class
thesis_figures/   redraws the thesis result figures at print size from results/
```

The `*_run.log` files next to each notebook are the console logs of the runs that produced the reported numbers.

### Notebooks behind the thesis results

| Thesis section | Notebook |
|---|---|
| Visual branch (Sec. 4.2.2) | `notebooks/02_unimodal_training/01_visual_branch.ipynb` |
| Audio branch (Sec. 4.2.1) | `notebooks/02_unimodal_training/03_audio_branch_lightweight_efficientnet.ipynb` |
| **Proposed fusion model (Sec. 4.2.3)** | `notebooks/03_fusion_training_ravdess/03_fusion_lightweight_joint_PROPOSED.ipynb` |
| Frozen-backbone fusion baselines | `notebooks/03_fusion_training_ravdess/01_…`, `02_…` |
| CREMA-D validation (Sec. 4.2.3) | `notebooks/04_crema_d_validation/01_…`, `02_…`, `03_fusion_crema_PROPOSED.ipynb` |
| 8-class extension (Sec. 4.2.4) | `notebooks/05_ravdess_8class/` (proposed: `03b_fusion_8class_pitch_audio_PROPOSED.ipynb`) |

## 4. Additional experiments

| Experiment | Script | Key result |
|---|---|---|
| 1. Unseen emotion | `experiments/unseen_emotion/unseen_emotion_experiment.py` | The 96 neutral clips (576 predictions over 6 folds) are mapped mainly to *calm* (46.7%) and *sad* (34.2%), never to *happy* (0/576). |
| 2. Cross-dataset zero-shot | `experiments/cross_dataset_zeroshot_6class/cross_dataset_faithful.py` | RAVDESS 6-class CV accuracy 0.792; zero-shot CREMA-D accuracy 0.448 ± 0.012 (44,646 predictions). |
| 3. Preprocessing analysis | `experiments/preprocessing_analysis/preprocessing_analysis.py` | Normalised input lies in [-2.12, 2.64]; the clamp in the attention mask cancels the 1.15 eye/mouth boost. |
| Computational cost | `experiments/efficiency/efficiency_measurement.py` | 17.46M parameters (15.92M updated in joint fine-tuning), 22.4 GFLOPs per clip, 13.3 ms on an RTX 4050 Laptop GPU, 79.3 ms on CPU. |
| Significance tests | `experiments/efficiency/significance_tests.py` | Fusion beats each single modality in 6/6 folds (paired t-test p = 0.012 vs visual, p < 0.001 vs audio); the smaller ablation differences are not significant with 6 folds. |

The full write-up of Experiments 1–3 is in `experiments/additional_experiments_report/Additional_Experiments_Report.pdf`.
Experiment 3, the cost measurement and the significance tests need no data or checkpoints. Experiment 1 needs the trained checkpoints (see Section 6).

## 5. Setup

Python 3.13 and an NVIDIA GPU (CUDA 12.8) were used.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

### Data

The datasets are not redistributed here and must be obtained from their sources:

- **RAVDESS**: https://zenodo.org/records/1188976 (audio-visual speech, modality `01`)
- **CREMA-D**: https://github.com/CheyneyComputerScience/CREMA-D

The notebooks were run from a project root of `D:\Academic\Thesis` with this layout:

```
D:\Academic\Thesis\
  visual_dataset\<emotion>\*.jpg     6 face frames per RAVDESS clip   (01_data_preparation)
  audio_wav\<emotion>\*.wav          RAVDESS speech audio              (01_data_preparation)
  crema_visual\                      CREMA-D face frames
  CERMA\crema-d-mirror\AudioWAV\     CREMA-D audio
  visual_dataset_split.csv           = data_splits/visual_dataset_split.csv
  results\models\                    saved checkpoints
```

These paths are set in the first configuration cell of each notebook and script. To run elsewhere, edit them there.

## 6. Model checkpoints

The trained checkpoints (about 5.3 GB in total) are not included because of GitHub's file-size limits. All metrics,
confusion matrices, ROC curves and training curves are preserved in `results/` and in the notebook outputs.

## 7. Reference

Base paper: B. Mocanu, R. Tapu, T. Zaharia, "Multimodal emotion recognition using cross modal audio-video fusion with
attention and deep metric learning," *Image and Vision Computing*, vol. 133, 104676, 2023.
