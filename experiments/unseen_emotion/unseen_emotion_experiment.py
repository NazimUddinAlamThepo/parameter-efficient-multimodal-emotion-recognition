# -*- coding: utf-8 -*-
"""Unseen Emotion Experiment.

The proposed fusion model (fusion_joint_fold{0..5}.pth) was trained on 7 RAVDESS
classes: calm, happy, sad, angry, fear, disgust, surprised. RAVDESS's 8th native
class, "neutral", was excluded from training (Section 3.2.1 of the thesis: only
96 clips vs. 192 for every other class -> excluded for class balance).

This script feeds those 96 held-out, genuinely-never-trained-on neutral clips
through all 6 already-trained fold checkpoints (576 predictions total) and
reports the prediction distribution, to see whether the model has a systematic
"attractor" class for an emotion it has never seen.

Uses the exact same model classes, config constants, and eval-time (deterministic,
no augmentation) preprocessing as notebooks/03_fusion_training_ravdess/
03_fusion_lightweight_joint_PROPOSED.ipynb -- copied verbatim, not reimplemented
from scratch, so this is evaluated with the identical pipeline used for every
other number already in the thesis.
"""
import os
import re
import json
import numpy as np
import pandas as pd
import cv2
import librosa
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import torchvision.models as tvm
from torchvision.models import resnet18
from PIL import Image

# ================================================================
# Config (copied verbatim from 03_fusion_lightweight_joint_PROPOSED.ipynb)
# ================================================================
VISUAL_ROOT = r"D:\Academic\Thesis\visual_dataset\neutral"
AUDIO_ROOT = r"D:\Academic\Thesis\audio_wav\neutral"
MODEL_DIR = r"D:\Academic\Thesis\results\models"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT_DIR, exist_ok=True)

EMOTION_TO_IDX = {"calm": 0, "happy": 1, "sad": 2, "angry": 3, "fear": 4, "disgust": 5, "surprised": 6}
IDX_TO_EMOTION = {v: k for k, v in EMOTION_TO_IDX.items()}
NUM_CLASSES = 7
EMOTION_LABELS = [IDX_TO_EMOTION[i] for i in range(NUM_CLASSES)]

IMG_SIZE, RESIZE_SIZE, FRAMES_PER_CLIP = 224, 256, 6
SR, DURATION = 16000, 4.5
FIXED_SAMPLES = int(SR * DURATION)
N_MELS, N_FFT, HOP = 128, 1024, 256
N_FOLDS = 6

FUSION_HIDDEN, INPUT_DROPOUT, DROPOUT = 128, 0.4, 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# ================================================================
# Eval-time preprocessing (verbatim from the training notebook)
# ================================================================
class CLAHETransform:
    def __init__(self):
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __call__(self, im):
        a = np.array(im)
        lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


class Att:
    def __init__(self, s=IMG_SIZE):
        m = torch.ones(1, s, s)
        m[:, :50, :] *= 0.75
        m[:, 190:, :] *= 0.75
        m[:, 60:105, :] *= 1.15
        m[:, 135:185, :] *= 1.15
        self.m = m.clamp(0, 1)

    def __call__(self, t):
        return t * self.m


_clahe, _att = CLAHETransform(), Att()
_nm, _ns = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class ClipEvalTransform:
    def __call__(self, frames):
        frames = [TF.resize(f, RESIZE_SIZE) for f in frames]
        frames = [_clahe(f) for f in frames]
        frames = [TF.center_crop(f, IMG_SIZE) for f in frames]
        t = [TF.normalize(TF.to_tensor(f), _nm, _ns) for f in frames]
        return torch.stack([_att(x) for x in t])


eval_tf = ClipEvalTransform()


def _fit(y, n=FIXED_SAMPLES):
    return y[:n] if len(y) > n else np.pad(y, (0, n - len(y)))


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def load_mel3(path):
    y, _ = librosa.load(path, sr=SR)
    y = _fit(y)
    m = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP),
        ref=np.max)
    return torch.from_numpy(_z(m).astype(np.float32)).unsqueeze(0).repeat(3, 1, 1)


# ================================================================
# Model classes (verbatim from the training notebook)
# ================================================================
class VisualCRNN(nn.Module):
    def __init__(self, gru_hidden=128, dropout=0.45, feat_dropout=0.35):
        super().__init__()
        b = resnet18(weights=None)
        self.conv1, self.bn1, self.relu, self.maxpool = b.conv1, b.bn1, b.relu, b.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = b.layer1, b.layer2, b.layer3, b.layer4
        self.avgpool = b.avgpool
        self.feat_dim = b.fc.in_features
        self.feat_dropout = nn.Dropout(feat_dropout)
        self.gru = nn.GRU(self.feat_dim, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(gru_hidden * 2, NUM_CLASSES)

    def _feat(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return self.avgpool(x).flatten(1)

    def embed(self, x):
        B, T, C, H, W = x.shape
        f = self._feat(x.view(B * T, C, H, W)).view(B, T, self.feat_dim)
        f = self.feat_dropout(f)
        g, _ = self.gru(f)
        return g.mean(1)


class EffAudioNet(nn.Module):
    def __init__(self, gru_hidden=192, dropout=0.4):
        super().__init__()
        self.features = tvm.efficientnet_b0(weights=None).features
        with torch.no_grad():
            self.feat_dim = self.features(torch.zeros(1, 3, 128, 282)).shape[1]
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))
        self.gru = nn.GRU(self.feat_dim, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(gru_hidden * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(gru_hidden * 2, NUM_CLASSES)

    def embed(self, x):
        f = self.features(x)
        f = self.freq_pool(f).squeeze(2).transpose(1, 2)
        g, _ = self.gru(f)
        w = torch.softmax(self.attn(g), 1)
        return (g * w).sum(1)


class JointFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = VisualCRNN()
        self.audio = EffAudioNet()
        self.head = nn.Sequential(
            nn.Dropout(INPUT_DROPOUT),
            nn.Linear(256 + 384, FUSION_HIDDEN), nn.ReLU(),
            nn.Dropout(DROPOUT), nn.Linear(FUSION_HIDDEN, NUM_CLASSES))

    def forward(self, clip, mel):
        v = self.visual.embed(clip)
        a = self.audio.embed(mel)
        return self.head(torch.cat([v, a], dim=1))


# ================================================================
# Build the held-out "neutral" clip list (modality-01 only, matching the
# thesis's own convention that "the video-only modality 02 has no genuine
# speech signal and is therefore not used")
# ================================================================
def get_ravdess_id(fp):
    fn = os.path.basename(str(fp))
    fn = re.sub(r"\.[a-zA-Z]+$", "", fn)
    fn = re.sub(r"_frame\d+$", "", fn)
    return fn


visual_files = [f for f in os.listdir(VISUAL_ROOT) if f.endswith(".jpg")]
vdf = pd.DataFrame({"filepath": [os.path.join(VISUAL_ROOT, f) for f in visual_files]})
vdf["ravdess_id"] = vdf["filepath"].apply(get_ravdess_id)
vdf["frame_idx"] = vdf["filepath"].apply(lambda p: int(re.search(r"_frame(\d+)\.", p).group(1)))
vdf = vdf.sort_values(["ravdess_id", "frame_idx"])
visual_clips = {rid: list(g["filepath"]) for rid, g in vdf.groupby("ravdess_id")}

audio_files = [f for f in os.listdir(AUDIO_ROOT) if f.startswith("01-") and f.lower().endswith(".wav")]
rows = []
for f in audio_files:
    rid = f[:-4]
    actor = int(f.split("-")[6].split(".")[0])
    rows.append({"ravdess_id": rid, "audio_path": os.path.join(AUDIO_ROOT, f), "actor": actor})
adf = pd.DataFrame(rows)
adf["frame_paths"] = adf["ravdess_id"].map(visual_clips)
neutral_df = adf.dropna(subset=["frame_paths"]).reset_index(drop=True)

print(f"Held-out 'neutral' clips found (modality-01, audio+video both present): {len(neutral_df)}")
assert len(neutral_df) == 96, f"expected 96 modality-01 neutral clips, got {len(neutral_df)}"

# ================================================================
# Run inference with all 6 fold checkpoints, pooling predictions
# (mirrors the thesis's own convention: "reloading each fold's saved
# checkpoint and pooling its test-set probabilities")
# ================================================================
all_records = []

for fold in range(N_FOLDS):
    ckpt_path = os.path.join(MODEL_DIR, f"fusion_joint_fold{fold}.pth")
    model = JointFusion().to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        for i, row in neutral_df.iterrows():
            paths = list(row["frame_paths"])
            while len(paths) < FRAMES_PER_CLIP:
                paths.append(paths[-1])
            frames = [Image.open(p).convert("RGB") for p in paths[:FRAMES_PER_CLIP]]
            clip = eval_tf(frames).unsqueeze(0).to(device)
            mel = load_mel3(row["audio_path"]).unsqueeze(0).to(device)

            logits = model(clip, mel)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred = int(np.argmax(probs))

            all_records.append({
                "fold": fold,
                "ravdess_id": row["ravdess_id"],
                "actor": row["actor"],
                "pred_idx": pred,
                "pred_label": IDX_TO_EMOTION[pred],
                "confidence": float(probs[pred]),
                **{f"p_{IDX_TO_EMOTION[c]}": float(probs[c]) for c in range(NUM_CLASSES)},
            })
    print(f"fold {fold} done ({len(neutral_df)} clips)")
    del model
    torch.cuda.empty_cache()

results_df = pd.DataFrame(all_records)
results_df.to_csv(os.path.join(OUT_DIR, "unseen_emotion_predictions.csv"), index=False)

# ================================================================
# Report the prediction distribution
# ================================================================
print("\n" + "=" * 60)
print(f"UNSEEN EMOTION EXPERIMENT: neutral clips through all {N_FOLDS} folds")
print(f"Total predictions: {len(results_df)} (96 clips x {N_FOLDS} folds)")
print("=" * 60)

dist = results_df["pred_label"].value_counts()
dist_pct = (dist / len(results_df) * 100).round(2)
print("\nPooled prediction distribution (all folds combined):")
for label in EMOTION_LABELS:
    n = dist.get(label, 0)
    pct = dist_pct.get(label, 0.0)
    print(f"  {label:>10s}: {n:4d} / {len(results_df)}  ({pct:5.2f}%)")

print("\nMean softmax probability assigned to each class (averaged over all predictions):")
for label in EMOTION_LABELS:
    col = f"p_{label}"
    print(f"  {label:>10s}: {results_df[col].mean():.4f}")

print("\nPer-fold top predicted class:")
for fold in range(N_FOLDS):
    sub = results_df[results_df["fold"] == fold]
    top = sub["pred_label"].value_counts()
    print(f"  fold {fold}: " + ", ".join(f"{k}={v}" for k, v in top.items()))

print("\nMean confidence (softmax prob of the predicted class), overall:", round(results_df["confidence"].mean(), 4))

summary_path = os.path.join(OUT_DIR, "unseen_emotion_summary.json")
with open(summary_path, "w") as f:
    json.dump({
        "n_clips": 96,
        "n_folds": N_FOLDS,
        "n_predictions": len(results_df),
        "distribution_pct": dist_pct.to_dict(),
        "distribution_count": dist.to_dict(),
        "mean_prob_per_class": {l: float(results_df[f"p_{l}"].mean()) for l in EMOTION_LABELS},
        "mean_confidence": float(results_df["confidence"].mean()),
    }, f, indent=2)
print("\nSaved:", summary_path)
print("Saved:", os.path.join(OUT_DIR, "unseen_emotion_predictions.csv"))
