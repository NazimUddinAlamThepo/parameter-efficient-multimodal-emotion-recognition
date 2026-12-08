# -*- coding: utf-8 -*-
"""Proposed Experiment (faithful re-run): train on the 6 RAVDESS emotion
classes shared with CREMA-D (angry, disgust, fear, happy, neutral, sad --
RAVDESS-only "calm"/"surprised" excluded from training entirely), then
evaluate zero-shot on CREMA-D with no further training.

Every training mechanic below is copied verbatim, cell-by-cell, from the
project's own notebooks:
  - visual branch   <- notebooks/02_unimodal_training/01_visual_branch.ipynb
  - audio branch    <- notebooks/02_unimodal_training/03_audio_branch_lightweight_efficientnet.ipynb
                       (efficientnet_b0 backbone only -- the one the fusion
                       notebook actually loads; mobilenet_v3_small is also
                       trained in that notebook for comparison but is never
                       used downstream, so it is not reproduced here)
  - fusion          <- notebooks/03_fusion_training_ravdess/03_fusion_lightweight_joint_PROPOSED.ipynb

The ONLY changes from those notebooks are:
  1. EMOTION_TO_IDX / NUM_CLASSES restricted to the 6 shared classes
     (neutral added in, calm/surprised dropped -- everything else, every
     hyperparameter, every LR/WD/epoch/patience value, every unfreeze
     schedule, every checkpoint-selection formula, is untouched).
  2. Checkpoints are saved to a separate models_6class/ directory so the
     real 7-class checkpoints referenced elsewhere in the thesis are never
     touched.
  3. After the normal 6-fold RAVDESS train/val/test cross-validation
     (kept as-is, for a sanity check against the known 7-class numbers),
     each fold's fusion checkpoint is ADDITIONALLY evaluated on the full
     CREMA-D dataset with the SAME deterministic evaluate() function used
     for the RAVDESS test set -- no TTA, no fine-tuning, no changes.
"""
import os, re, json, random, time
import numpy as np
import pandas as pd
import cv2
import librosa
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import torchvision.models as tvm
from torchvision.models import resnet18, ResNet18_Weights, EfficientNet_B0_Weights

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import label_binarize

t0 = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, flush=True)

SEED = 42
def reseed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
reseed(SEED)

# ================================================================
# Shared config -- ONLY the class list changed from the notebooks
# ================================================================
EMOTION_TO_IDX = {"angry": 0, "disgust": 1, "fear": 2, "happy": 3, "neutral": 4, "sad": 5}
IDX_TO_EMOTION = {v: k for k, v in EMOTION_TO_IDX.items()}
NUM_CLASSES = 6
EMOTION_LABELS = [IDX_TO_EMOTION[i] for i in range(NUM_CLASSES)]

VISUAL_CSV = r"D:\Academic\Thesis\visual_dataset_split.csv"
RAVDESS_VISUAL_ROOT = r"D:\Academic\Thesis\visual_dataset"
RAVDESS_AUDIO_ROOT = r"D:\Academic\Thesis\audio_wav"
CREMA_VISUAL_ROOT = r"D:\Academic\Thesis\crema_visual"
CREMA_AUDIO_ROOT = r"D:\Academic\Thesis\CERMA\crema-d-mirror\AudioWAV"

OUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
MODEL_DIR = os.path.join(OUT_ROOT, "models_6class")
RESULTS_DIR = os.path.join(OUT_ROOT, "results")
os.makedirs(MODEL_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)

N_FOLDS, FOLD_SIZE = 6, 4
print("Classes:", EMOTION_LABELS, flush=True)

def gap_score_max0(val_auc, val_loss, train_loss, penalty):
    return val_auc - penalty * max(0.0, val_loss - train_loss)

def gap_score_abs(val_auc, val_loss, train_loss, penalty):
    return val_auc - penalty * abs(val_loss - train_loss)

# ================================================================
# Preprocessing -- verbatim, shared by all three stages
# ================================================================
IMG_SIZE, RESIZE_SIZE, FRAMES_PER_CLIP = 224, 256, 6

class CLAHETransform:
    def __init__(self, clip_limit=2.0, tile_grid=(8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    def __call__(self, pil_img):
        img = np.array(pil_img); lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))

class EmotionAttentionMask:
    def __init__(self, img_size=224):
        mask = torch.ones(1, img_size, img_size)
        mask[:, :50, :] *= 0.75; mask[:, 190:, :] *= 0.75
        mask[:, 60:105, :] *= 1.15; mask[:, 135:185, :] *= 1.15
        self.mask = mask.clamp(0.0, 1.0)
    def __call__(self, tensor):
        return tensor * self.mask.to(tensor.device)

_clahe = CLAHETransform(); _att_mask = EmotionAttentionMask(IMG_SIZE)
_nm, _ns = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

class ClipTrainTransform:
    def __call__(self, frames):
        frames = [TF.resize(f, RESIZE_SIZE) for f in frames]; frames = [_clahe(f) for f in frames]
        i, j, h, w = transforms.RandomCrop.get_params(frames[0], output_size=(IMG_SIZE, IMG_SIZE))
        frames = [TF.crop(f, i, j, h, w) for f in frames]
        if random.random() < 0.5: frames = [TF.hflip(f) for f in frames]
        angle = random.uniform(-5, 5); frames = [TF.rotate(f, angle, fill=0) for f in frames]
        b, c, s, h_ = random.uniform(0.7,1.3), random.uniform(0.7,1.3), random.uniform(0.9,1.1), random.uniform(-0.02,0.02)
        frames = [TF.adjust_brightness(f, b) for f in frames]; frames = [TF.adjust_contrast(f, c) for f in frames]
        frames = [TF.adjust_saturation(f, s) for f in frames]; frames = [TF.adjust_hue(f, h_) for f in frames]
        if random.random() < 0.05: frames = [TF.to_grayscale(f, num_output_channels=3) for f in frames]
        tensors = [TF.to_tensor(f) for f in frames]
        tensors = [TF.normalize(t, _nm, _ns) for t in tensors]
        if random.random() < 0.2:
            params = transforms.RandomErasing.get_params(tensors[0], scale=(0.02,0.08), ratio=(0.5,2.0), value=[0])
            tensors = [TF.erase(t, *params) for t in tensors]
        tensors = [_att_mask(t) for t in tensors]
        return torch.stack(tensors)

class ClipEvalTransform:
    def __call__(self, frames):
        frames = [TF.resize(f, RESIZE_SIZE) for f in frames]; frames = [_clahe(f) for f in frames]
        frames = [TF.center_crop(f, IMG_SIZE) for f in frames]
        tensors = [TF.to_tensor(f) for f in frames]
        tensors = [TF.normalize(t, _nm, _ns) for t in tensors]
        tensors = [_att_mask(t) for t in tensors]
        return torch.stack(tensors)

train_clip_tf, eval_clip_tf = ClipTrainTransform(), ClipEvalTransform()

SR, DURATION = 16000, 4.5
FIXED_SAMPLES = int(SR * DURATION)
N_MELS, N_FFT, HOP = 128, 1024, 256

def _fit_length(y, n=FIXED_SAMPLES):
    return y[:n] if len(y) > n else np.pad(y, (0, n - len(y)))

def speed_perturb(y, rate):
    n_out = int(round(len(y) / rate))
    if n_out < 2: return y
    idx = np.linspace(0, len(y) - 1, n_out)
    return np.interp(idx, np.arange(len(y)), y).astype(np.float32)

def augment_waveform(y):
    if random.random() < 0.7: y = speed_perturb(y, random.choice([0.9, 0.95, 1.05, 1.1]))
    if random.random() < 0.5: y = np.roll(y, random.randint(-int(0.1*SR), int(0.1*SR)))
    if random.random() < 0.5: y = y * random.uniform(0.8, 1.25)
    if random.random() < 0.4:
        rms = np.sqrt(np.mean(y**2)) + 1e-8
        y = y + np.random.randn(len(y)).astype(np.float32) * rms * random.uniform(0.002, 0.015)
    return _fit_length(y.astype(np.float32))

def load_logmel(path, train=False):
    y, _ = librosa.load(path, sr=SR); y = _fit_length(y)
    if train: y = augment_waveform(y)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
    return mel_db.astype(np.float32)

class SpecAugment:
    def __init__(self, freq_mask_param=12, time_mask_param=24, n_freq_masks=1, n_time_masks=2, p=0.6):
        self.f, self.t = freq_mask_param, time_mask_param
        self.nf, self.nt, self.p = n_freq_masks, n_time_masks, p
    def __call__(self, mel):
        if random.random() >= self.p: return mel
        mel = mel.clone(); fill = mel.mean()
        n_mels, T = mel.shape[1], mel.shape[2]
        for _ in range(self.nf):
            f = random.randint(0, self.f)
            if 0 < f < n_mels:
                f0 = random.randint(0, n_mels - f); mel[:, f0:f0+f, :] = fill
        for _ in range(self.nt):
            t = random.randint(0, self.t)
            if 0 < t < T:
                t0 = random.randint(0, T - t); mel[:, :, t0:t0+t] = fill
        return mel

spec_augment = SpecAugment()

def _z(x): return (x - x.mean()) / (x.std() + 1e-6)
def load_mel3(path, train=False):
    y, _ = librosa.load(path, sr=SR); y = _fit_length(y)
    if train: y = augment_waveform(y)
    m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP), ref=np.max)
    return torch.from_numpy(_z(m).astype(np.float32)).unsqueeze(0).repeat(3, 1, 1)

# ================================================================
# STAGE 1 -- Visual branch (verbatim from 01_visual_branch.ipynb)
# ================================================================
VIS_BATCH_SIZE = 16
VIS_WARMUP_EPOCHS, VIS_EPOCHS, VIS_PATIENCE = 6, 40, 6
VIS_MIXUP_ALPHA, VIS_GAP_PENALTY = 0.3, 0.15

class VisualCRNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, gru_hidden=128, dropout=0.45, feat_dropout=0.35, pretrained=True):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1, self.bn1, self.relu, self.maxpool = backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
        self.avgpool = backbone.avgpool
        self.feat_dim = backbone.fc.in_features
        self.feat_dropout = nn.Dropout(feat_dropout)
        self.gru = nn.GRU(self.feat_dim, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(gru_hidden * 2, num_classes)
        self.embedding_dim = gru_hidden * 2
    def extract_frame_features(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return self.avgpool(x).flatten(1)
    def forward(self, x, return_embedding=False):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.extract_frame_features(x).view(B, T, self.feat_dim)
        feats = self.feat_dropout(feats)
        gru_out, _ = self.gru(feats)
        pooled = gru_out.mean(dim=1)
        emb = self.dropout(pooled)
        logits = self.classifier(emb)
        return (logits, pooled) if return_embedding else logits
    def embed(self, x):
        _, pooled = self.forward(x, return_embedding=True)
        return pooled

def evaluate_visual(model, loader, criterion):
    model.eval(); total_loss = 0.; y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for clips, labels in loader:
            clips, labels = clips.to(device), labels.to(device)
            logits = model(clips); loss = criterion(logits, labels); total_loss += loss.item()
            probs = F.softmax(logits, dim=-1)
            y_true.extend(labels.cpu().numpy()); y_pred.extend(probs.argmax(dim=-1).cpu().numpy()); y_prob.extend(probs.cpu().numpy())
    y_prob = np.array(y_prob); y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    acc = accuracy_score(y_true, y_pred); f1 = f1_score(y_true, y_pred, average="weighted")
    auc = roc_auc_score(y_true, y_prob, multi_class="ovr")
    return total_loss/len(loader), acc, f1, auc, np.array(y_true), np.array(y_pred)

class ClipFrameDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True); self.transform = transform
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        paths = list(row["frame_paths"])
        while len(paths) < FRAMES_PER_CLIP: paths.append(paths[-1])
        paths = paths[:FRAMES_PER_CLIP]
        frames = [Image.open(p).convert("RGB") for p in paths]
        return self.transform(frames), int(row["label"])

def mixup_clips(clips, labels, alpha):
    if alpha <= 0: return clips, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(clips.size(0), device=clips.device)
    return lam*clips + (1-lam)*clips[index], labels, labels[index], lam

def build_visual_clip_df():
    vdf = pd.read_csv(VISUAL_CSV)
    vdf = vdf[vdf["emotion"].isin([e for e in EMOTION_TO_IDX if e != "neutral"])].copy()
    vdf["ravdess_id"] = vdf["filepath"].apply(lambda p: re.sub(r"_frame\d+$", "", re.sub(r"\.[a-zA-Z]+$", "", str(p).replace("\\","/").split("/")[-1])))
    vdf["frame_idx"] = vdf["filepath"].apply(lambda p: int(re.search(r"_frame(\d+)\.", p).group(1)))
    vdf = vdf.sort_values(["ravdess_id", "frame_idx"])

    neutral_dir = os.path.join(RAVDESS_VISUAL_ROOT, "neutral")
    nrows = []
    for fname in os.listdir(neutral_dir):
        m = re.match(r"(.+)_frame(\d+)\.jpg$", fname)
        if not m: continue
        nrows.append({"filepath": os.path.join(neutral_dir, fname), "emotion": "neutral",
                      "ravdess_id": m.group(1), "frame_idx": int(m.group(2)), "actor": int(m.group(1).split("-")[6])})
    ndf = pd.DataFrame(nrows).sort_values(["ravdess_id", "frame_idx"])

    full = pd.concat([vdf[["filepath","emotion","ravdess_id","frame_idx","actor"]], ndf], ignore_index=True)
    full["label"] = full["emotion"].map(EMOTION_TO_IDX)

    clip_rows = []
    for rid, g in full.groupby("ravdess_id"):
        clip_rows.append({"ravdess_id": rid, "frame_paths": list(g.sort_values("frame_idx")["filepath"]),
                           "label": int(g["label"].iloc[0]), "emotion": g["emotion"].iloc[0], "actor": int(g["actor"].iloc[0])})
    return pd.DataFrame(clip_rows)

def train_visual_fold(clip_df, all_actors, actor_folds, fold_idx):
    test_actors = actor_folds[fold_idx]; val_actors = actor_folds[(fold_idx+1) % N_FOLDS]
    train_actors = [a for a in all_actors if a not in test_actors and a not in val_actors]
    print(f"\n[VISUAL] Fold {fold_idx} | test={test_actors} val={val_actors}", flush=True)
    reseed(SEED)

    tr = clip_df[clip_df["actor"].isin(train_actors)].reset_index(drop=True)
    va = clip_df[clip_df["actor"].isin(val_actors)].reset_index(drop=True)
    te = clip_df[clip_df["actor"].isin(test_actors)].reset_index(drop=True)
    print(f"  Train {len(tr)} Val {len(va)} Test {len(te)}", flush=True)

    train_loader = DataLoader(ClipFrameDataset(tr, train_clip_tf), batch_size=VIS_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(ClipFrameDataset(va, eval_clip_tf), batch_size=VIS_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(ClipFrameDataset(te, eval_clip_tf), batch_size=VIS_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    class_weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=tr["label"].values)
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    model = VisualCRNN().to(device)
    for name, param in model.named_parameters():
        if not name.startswith(("gru", "classifier")): param.requires_grad = False

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_score, best_auc_at_best, patience_counter = -1e9, 0., 0
    best_path = os.path.join(MODEL_DIR, f"visual_crnn_fold{fold_idx}.pth")
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": [], "val_auc": []}

    for epoch in range(1, VIS_EPOCHS + 1):
        if epoch == VIS_WARMUP_EPOCHS + 1:
            for p in model.layer3.parameters(): p.requires_grad = True
            for p in model.layer4.parameters(): p.requires_grad = True
            for p in model.gru.parameters(): p.requires_grad = True
            for p in model.classifier.parameters(): p.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": model.layer3.parameters(), "lr": 3e-5, "weight_decay": 6e-3},
                {"params": model.layer4.parameters(), "lr": 1e-4, "weight_decay": 6e-3},
                {"params": model.gru.parameters(), "lr": 3e-4, "weight_decay": 1.5e-3},
                {"params": model.classifier.parameters(), "lr": 3e-4, "weight_decay": 1.5e-3},
            ])
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

        model.train(); running_loss = 0.
        for clips, labels in train_loader:
            clips, labels = clips.to(device), labels.to(device)
            clips, labels_a, labels_b, lam = mixup_clips(clips, labels, VIS_MIXUP_ALPHA)
            optimizer.zero_grad()
            logits = model(clips)
            loss = lam*criterion(logits, labels_a) + (1-lam)*criterion(logits, labels_b)
            loss.backward(); optimizer.step(); running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        val_loss, val_acc, val_f1, val_auc, _, _ = evaluate_visual(model, val_loader, criterion)
        scheduler.step(val_auc)
        for k, v in zip(history, [train_loss, val_loss, val_acc, val_f1, val_auc]): history[k].append(v)

        gap_now = val_loss - train_loss
        score = gap_score_max0(val_auc, val_loss, train_loss, VIS_GAP_PENALTY)
        mark = ""
        if score > best_score:
            best_score, best_auc_at_best, patience_counter = score, val_auc, 0
            torch.save(model.state_dict(), best_path); mark = " *best"
        else:
            patience_counter += 1
        print(f"  Ep {epoch:02d}/{VIS_EPOCHS} Tr={train_loss:.4f} Val={val_loss:.4f} acc={val_acc:.4f} auc={val_auc:.4f} gap={gap_now:+.4f}{mark}", flush=True)
        if patience_counter >= VIS_PATIENCE:
            print(f"  Early stop @ {epoch}", flush=True); break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_loss, test_acc, test_f1, test_auc, y_true, y_pred = evaluate_visual(model, test_loader, criterion)
    print(f"  >> VISUAL fold {fold_idx} TEST acc={test_acc:.4f} f1={test_f1:.4f} auc={test_auc:.4f}", flush=True)
    return {"fold": fold_idx, "test_acc": float(test_acc), "test_f1": float(test_f1), "test_auc": float(test_auc)}

# ================================================================
# STAGE 2 -- Audio branch, efficientnet_b0 only (verbatim from
# 03_audio_branch_lightweight_efficientnet.ipynb)
# ================================================================
AUD_BATCH_SIZE = 16
AUD_WARMUP_EPOCHS, AUD_EPOCHS, AUD_PATIENCE = 5, 45, 8
AUD_MIXUP_ALPHA, AUD_GAP_PENALTY = 0.2, 0.15
GRU_HIDDEN = 192
N_FINETUNE_BLOCKS = 3

class PretrainedAudioNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, gru_hidden=GRU_HIDDEN, dropout=0.4, pretrained=True):
        super().__init__()
        self.n_finetune = N_FINETUNE_BLOCKS
        self.features = tvm.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None).features
        with torch.no_grad():
            probe = self.features(torch.zeros(1, 3, N_MELS, 282))
        self.feat_dim = probe.shape[1]
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))
        self.gru = nn.GRU(self.feat_dim, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(gru_hidden * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(gru_hidden * 2, num_classes)
        self.embedding_dim = gru_hidden * 2
    def freeze_backbone(self):
        for p in self.features.parameters(): p.requires_grad = False
    def unfreeze_last_blocks(self):
        for block in list(self.features.children())[-self.n_finetune:]:
            for p in block.parameters(): p.requires_grad = True
    def finetune_parameters(self):
        params = []
        for block in list(self.features.children())[-self.n_finetune:]:
            params.extend(block.parameters())
        return params
    def head_parameters(self):
        return list(self.gru.parameters()) + list(self.attn.parameters()) + list(self.classifier.parameters())
    def forward(self, x, return_embedding=False):
        f = self.features(x); f = self.freq_pool(f); f = f.squeeze(2).transpose(1, 2)
        gru_out, _ = self.gru(f)
        w = torch.softmax(self.attn(gru_out), dim=1)
        pooled = (gru_out * w).sum(dim=1)
        logits = self.classifier(self.dropout(pooled))
        return (logits, pooled) if return_embedding else logits
    def embed(self, x):
        _, pooled = self.forward(x, return_embedding=True)
        return pooled

def evaluate_audio(model, loader, criterion):
    model.eval(); total_loss = 0.; y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for mels, labels in loader:
            mels, labels = mels.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(mels); loss = criterion(logits, labels)
            total_loss += loss.item()
            probs = F.softmax(logits.float(), dim=-1)
            y_true.extend(labels.cpu().numpy()); y_pred.extend(probs.argmax(dim=-1).cpu().numpy()); y_prob.extend(probs.cpu().numpy())
    y_prob = np.array(y_prob); y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    return (total_loss/len(loader), accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="weighted"),
            roc_auc_score(y_true, y_prob, multi_class="ovr"), np.array(y_true), np.array(y_pred))

class MelClipDataset(Dataset):
    def __init__(self, dataframe, train=False):
        self.df = dataframe.reset_index(drop=True); self.train = train
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        mel = load_logmel(row["filepath"], train=self.train)
        t = torch.from_numpy(mel).unsqueeze(0)
        if self.train: t = spec_augment(t)
        return t.repeat(3, 1, 1), int(row["label"])

def mixup_mels(mels, labels, alpha=AUD_MIXUP_ALPHA):
    if alpha <= 0: return mels, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(mels.size(0), device=mels.device)
    return lam*mels + (1-lam)*mels[index], labels, labels[index], lam

def build_audio_clip_df():
    rows = []
    for folder_name in sorted(os.listdir(RAVDESS_AUDIO_ROOT)):
        if folder_name not in EMOTION_TO_IDX: continue
        emotion_dir = os.path.join(RAVDESS_AUDIO_ROOT, folder_name)
        if not os.path.isdir(emotion_dir): continue
        for fname in os.listdir(emotion_dir):
            if not (fname.startswith("01-") and fname.lower().endswith(".wav")): continue
            actor_id = int(fname.split("-")[6].split(".")[0])
            rows.append({"filepath": os.path.join(emotion_dir, fname), "emotion": folder_name,
                         "label": EMOTION_TO_IDX[folder_name], "actor": actor_id})
    return pd.DataFrame(rows)

def train_audio_fold(clip_df, all_actors, actor_folds, fold_idx):
    test_actors = actor_folds[fold_idx]; val_actors = actor_folds[(fold_idx+1) % N_FOLDS]
    train_actors = [a for a in all_actors if a not in test_actors and a not in val_actors]
    print(f"\n[AUDIO] Fold {fold_idx} | test={test_actors} val={val_actors}", flush=True)
    reseed(SEED)

    tr = clip_df[clip_df["actor"].isin(train_actors)].reset_index(drop=True)
    va = clip_df[clip_df["actor"].isin(val_actors)].reset_index(drop=True)
    te = clip_df[clip_df["actor"].isin(test_actors)].reset_index(drop=True)
    print(f"  Train {len(tr)} Val {len(va)} Test {len(te)}", flush=True)

    train_loader = DataLoader(MelClipDataset(tr, True), batch_size=AUD_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(MelClipDataset(va, False), batch_size=AUD_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(MelClipDataset(te, False), batch_size=AUD_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    cw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=tr["label"].values)
    cw = torch.tensor(cw, dtype=torch.float32).to(device)

    model = PretrainedAudioNet().to(device)
    model.freeze_backbone()
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.head_parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    best_score, best_auc, patience_ctr, unfrozen = -1e9, 0., 0, False
    best_path = os.path.join(MODEL_DIR, f"audio_efficientnet_b0_fold{fold_idx}.pth")
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": [], "val_auc": []}

    for epoch in range(1, AUD_EPOCHS + 1):
        if epoch == AUD_WARMUP_EPOCHS + 1 and not unfrozen:
            model.unfreeze_last_blocks()
            optimizer = torch.optim.AdamW([
                {"params": model.finetune_parameters(), "lr": 1e-4, "weight_decay": 3e-3},
                {"params": model.head_parameters(), "lr": 5e-4, "weight_decay": 1e-3},
            ])
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
            unfrozen = True

        model.train(); running = 0.
        for mels, labels in train_loader:
            mels, labels = mels.to(device), labels.to(device)
            mels, la, lb, lam = mixup_mels(mels, labels)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(mels); loss = lam*criterion(logits, la) + (1-lam)*criterion(logits, lb)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            running += loss.item()

        train_loss = running / len(train_loader)
        val_loss, val_acc, val_f1, val_auc, _, _ = evaluate_audio(model, val_loader, criterion)
        scheduler.step(val_auc)
        for k, v in zip(history, [train_loss, val_loss, val_acc, val_f1, val_auc]): history[k].append(v)

        gap = val_loss - train_loss
        score = gap_score_max0(val_auc, val_loss, train_loss, AUD_GAP_PENALTY)
        mark = ""
        if score > best_score:
            best_score, best_auc, patience_ctr = score, val_auc, 0
            torch.save(model.state_dict(), best_path); mark = " *best"
        else:
            patience_ctr += 1
        print(f"  Ep {epoch:02d}/{AUD_EPOCHS} [{'warm' if not unfrozen else 'ft'}] Tr={train_loss:.4f} Val={val_loss:.4f} acc={val_acc:.4f} auc={val_auc:.4f} gap={gap:+.4f}{mark}", flush=True)
        if unfrozen and patience_ctr >= AUD_PATIENCE:
            print(f"  Early stop @ {epoch}", flush=True); break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    _, test_acc, test_f1, test_auc, y_true, y_pred = evaluate_audio(model, test_loader, criterion)
    print(f"  >> AUDIO fold {fold_idx} TEST acc={test_acc:.4f} f1={test_f1:.4f} auc={test_auc:.4f}", flush=True)
    del model; torch.cuda.empty_cache()
    return {"fold": fold_idx, "test_acc": float(test_acc), "test_f1": float(test_f1), "test_auc": float(test_auc)}

# ================================================================
# STAGE 3 -- Fusion (verbatim from 03_fusion_lightweight_joint_PROPOSED.ipynb)
# ================================================================
FUS_BATCH_SIZE = 12
FUS_WARMUP_EPOCHS, FUS_EPOCHS, FUS_PATIENCE = 4, 30, 6
FUS_MIXUP_ALPHA, FUS_GAP_PENALTY = 0.2, 0.3
FUSION_HIDDEN, INPUT_DROPOUT, DROPOUT = 128, 0.4, 0.5
HEAD_LR, HEAD_WD = 3e-4, 5e-3
BACKBONE_LR, BACKBONE_WD = 3e-5, 1e-3

class VisualCRNNFusion(nn.Module):
    def __init__(self, gru_hidden=128, dropout=0.45, feat_dropout=0.35):
        super().__init__()
        b = resnet18(weights=None)
        self.conv1,self.bn1,self.relu,self.maxpool = b.conv1,b.bn1,b.relu,b.maxpool
        self.layer1,self.layer2,self.layer3,self.layer4 = b.layer1,b.layer2,b.layer3,b.layer4
        self.avgpool = b.avgpool; self.feat_dim = b.fc.in_features
        self.feat_dropout = nn.Dropout(feat_dropout)
        self.gru = nn.GRU(self.feat_dim, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout); self.classifier = nn.Linear(gru_hidden*2, NUM_CLASSES)
    def _feat(self, x):
        x=self.conv1(x);x=self.bn1(x);x=self.relu(x);x=self.maxpool(x)
        x=self.layer1(x);x=self.layer2(x);x=self.layer3(x);x=self.layer4(x)
        return self.avgpool(x).flatten(1)
    def embed(self, x):
        B,T,C,H,W = x.shape
        f = self._feat(x.view(B*T,C,H,W)).view(B,T,self.feat_dim)
        f = self.feat_dropout(f)
        g,_ = self.gru(f)
        return g.mean(1)

class EffAudioNetFusion(nn.Module):
    def __init__(self, gru_hidden=192, dropout=0.4):
        super().__init__()
        self.features = tvm.efficientnet_b0(weights=None).features
        with torch.no_grad(): self.feat_dim = self.features(torch.zeros(1,3,128,282)).shape[1]
        self.freq_pool = nn.AdaptiveAvgPool2d((1,None))
        self.gru = nn.GRU(self.feat_dim, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(gru_hidden*2,1); self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(gru_hidden*2, NUM_CLASSES)
    def embed(self, x):
        f = self.features(x); f = self.freq_pool(f).squeeze(2).transpose(1,2)
        g,_ = self.gru(f); w = torch.softmax(self.attn(g),1)
        return (g*w).sum(1)

class JointFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = VisualCRNNFusion()
        self.audio = EffAudioNetFusion()
        self.head = nn.Sequential(
            nn.Dropout(INPUT_DROPOUT), nn.Linear(256+384, FUSION_HIDDEN), nn.ReLU(),
            nn.Dropout(DROPOUT), nn.Linear(FUSION_HIDDEN, NUM_CLASSES))
    def load_pretrained(self, fold):
        self.visual.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"visual_crnn_fold{fold}.pth"), map_location="cpu", weights_only=True))
        self.audio.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"audio_efficientnet_b0_fold{fold}.pth"), map_location="cpu", weights_only=True))
    def freeze_backbones(self):
        for p in self.visual.parameters(): p.requires_grad = False
        for p in self.audio.parameters(): p.requires_grad = False
    def unfreeze_late(self):
        for m in (self.visual.layer3, self.visual.layer4, self.visual.gru):
            for p in m.parameters(): p.requires_grad = True
        for blk in list(self.audio.features.children())[-3:]:
            for p in blk.parameters(): p.requires_grad = True
        for m in (self.audio.gru, self.audio.attn):
            for p in m.parameters(): p.requires_grad = True
    def backbone_finetune_params(self):
        ps = []
        for m in (self.visual.layer3, self.visual.layer4, self.visual.gru, self.audio.gru, self.audio.attn):
            ps += list(m.parameters())
        for blk in list(self.audio.features.children())[-3:]: ps += list(blk.parameters())
        return ps
    def head_params(self): return list(self.head.parameters())
    def forward(self, clip, mel):
        v = self.visual.embed(clip); a = self.audio.embed(mel)
        return self.head(torch.cat([v, a], dim=1))

def evaluate_fusion(model, loader, crit):
    model.eval(); tot=0.; yt,yp,ypr=[],[],[]
    with torch.no_grad():
        for clip, mel, y in loader:
            clip,mel,y = clip.to(device), mel.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=(device.type=="cuda")):
                lo = model(clip, mel); loss = crit(lo, y)
            tot += loss.item()
            pr = F.softmax(lo.float(),-1)
            yt.extend(y.cpu().numpy()); yp.extend(pr.argmax(-1).cpu().numpy()); ypr.extend(pr.cpu().numpy())
    ypr=np.array(ypr); ypr=ypr/ypr.sum(1,keepdims=True)
    return (tot/len(loader), accuracy_score(yt,yp), f1_score(yt,yp,average="weighted"),
            roc_auc_score(yt,ypr,multi_class="ovr"), np.array(yt), np.array(yp), ypr)

class PairedDataset(Dataset):
    def __init__(self, df, train=False):
        self.df = df.reset_index(drop=True); self.train = train
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        paths = list(row["frame_paths"])
        while len(paths) < FRAMES_PER_CLIP: paths.append(paths[-1])
        frames = [Image.open(p).convert("RGB") for p in paths[:FRAMES_PER_CLIP]]
        clip = (train_clip_tf if self.train else eval_clip_tf)(frames)
        mel = load_mel3(row["audio_path"], train=self.train)
        return clip, mel, int(row["label"])

def mixup_fusion(clip, mel, y, alpha=FUS_MIXUP_ALPHA):
    if alpha <= 0: return clip, mel, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(clip.size(0), device=clip.device)
    return lam*clip+(1-lam)*clip[idx], lam*mel+(1-lam)*mel[idx], y, y[idx], lam

def build_paired_clip_df():
    vdf = pd.read_csv(VISUAL_CSV)
    vdf = vdf[vdf["emotion"].isin([e for e in EMOTION_TO_IDX if e != "neutral"])].copy()
    vdf["ravdess_id"] = vdf["filepath"].apply(lambda p: re.sub(r"_frame\d+$", "", re.sub(r"\.[a-zA-Z]+$", "", str(p).replace("\\","/").split("/")[-1])))
    vdf["frame_idx"] = vdf["filepath"].apply(lambda p: int(re.search(r"_frame(\d+)\.", p).group(1)))
    vdf = vdf.sort_values(["ravdess_id", "frame_idx"])
    visual_clips = {rid: list(g["filepath"]) for rid, g in vdf.groupby("ravdess_id")}

    neutral_dir = os.path.join(RAVDESS_VISUAL_ROOT, "neutral")
    nby = {}
    for fname in os.listdir(neutral_dir):
        m = re.match(r"(.+)_frame(\d+)\.jpg$", fname)
        if not m: continue
        nby.setdefault(m.group(1), []).append((int(m.group(2)), os.path.join(neutral_dir, fname)))
    for rid, frames in nby.items():
        frames.sort(key=lambda x: x[0])
        visual_clips[rid] = [p for _, p in frames]

    arows = []
    for folder in sorted(os.listdir(RAVDESS_AUDIO_ROOT)):
        if folder not in EMOTION_TO_IDX: continue
        d = os.path.join(RAVDESS_AUDIO_ROOT, folder)
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if f.startswith("01-") and f.lower().endswith(".wav"):
                arows.append({"ravdess_id": f[:-4], "audio_path": os.path.join(d, f),
                              "label": EMOTION_TO_IDX[folder], "actor": int(f.split("-")[6].split(".")[0])})
    adf = pd.DataFrame(arows)
    adf["frame_paths"] = adf["ravdess_id"].map(visual_clips)
    return adf.dropna(subset=["frame_paths"]).reset_index(drop=True)

def build_crema_clip_df():
    CREMA_CODE_TO_EMOTION = {"ANG":"angry","DIS":"disgust","FEA":"fear","HAP":"happy","NEU":"neutral","SAD":"sad"}
    crema_visual_clips = {}
    for emo in EMOTION_TO_IDX:
        d = os.path.join(CREMA_VISUAL_ROOT, emo)
        if not os.path.isdir(d): continue
        by_clip = {}
        for fname in os.listdir(d):
            m = re.match(r"(.+)_frame(\d+)\.jpg$", fname)
            if not m: continue
            by_clip.setdefault(m.group(1), []).append((int(m.group(2)), os.path.join(d, fname)))
        for cid, frames in by_clip.items():
            frames.sort(key=lambda x: x[0]); crema_visual_clips[cid] = [p for _, p in frames]
    crows = []
    for fname in sorted(os.listdir(CREMA_AUDIO_ROOT)):
        if not fname.lower().endswith(".wav"): continue
        parts = fname[:-4].split("_")
        if len(parts) < 4 or parts[2] not in CREMA_CODE_TO_EMOTION: continue
        emo = CREMA_CODE_TO_EMOTION[parts[2]]
        crows.append({"ravdess_id": fname[:-4], "audio_path": os.path.join(CREMA_AUDIO_ROOT, fname), "label": EMOTION_TO_IDX[emo]})
    cdf = pd.DataFrame(crows)
    cdf["frame_paths"] = cdf["ravdess_id"].map(crema_visual_clips)
    return cdf.dropna(subset=["frame_paths"]).reset_index(drop=True)

def train_fusion_fold(clip_df, all_actors, actor_folds, fold_idx, crema_df):
    test_a = actor_folds[fold_idx]; val_a = actor_folds[(fold_idx+1) % N_FOLDS]
    train_a = [a for a in all_actors if a not in test_a and a not in val_a]
    print(f"\n[FUSION] Fold {fold_idx} | test={test_a} val={val_a}", flush=True)
    reseed(SEED)

    tr = clip_df[clip_df["actor"].isin(train_a)].reset_index(drop=True)
    va = clip_df[clip_df["actor"].isin(val_a)].reset_index(drop=True)
    te = clip_df[clip_df["actor"].isin(test_a)].reset_index(drop=True)
    print(f"  Train {len(tr)} Val {len(va)} Test {len(te)}", flush=True)

    tl = DataLoader(PairedDataset(tr, True), batch_size=FUS_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    vl = DataLoader(PairedDataset(va, False), batch_size=FUS_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    el = DataLoader(PairedDataset(te, False), batch_size=FUS_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    cw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=tr["label"].values)
    cw = torch.tensor(cw, dtype=torch.float32).to(device)

    model = JointFusion().to(device)
    model.load_pretrained(fold_idx)
    model.freeze_backbones()
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.head_params(), lr=HEAD_LR, weight_decay=HEAD_WD)
    sched = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type=="cuda"))

    best_score, patience_ctr, unfrozen = -1e9, 0, False
    best_path = os.path.join(MODEL_DIR, f"fusion_joint_fold{fold_idx}.pth")
    hist = {"train_loss":[],"val_loss":[],"val_acc":[],"val_f1":[],"val_auc":[]}

    for ep in range(1, FUS_EPOCHS+1):
        if ep == FUS_WARMUP_EPOCHS+1 and not unfrozen:
            model.unfreeze_late()
            opt = torch.optim.AdamW([
                {"params": model.backbone_finetune_params(), "lr": BACKBONE_LR, "weight_decay": BACKBONE_WD},
                {"params": model.head_params(), "lr": HEAD_LR, "weight_decay": HEAD_WD},
            ])
            sched = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
            unfrozen = True; patience_ctr = 0

        model.train(); run = 0.
        for clip, mel, y in tl:
            clip,mel,y = clip.to(device), mel.to(device), y.to(device)
            clip,mel,ya,yb,lam = mixup_fusion(clip,mel,y)
            opt.zero_grad()
            with torch.autocast(device_type=device.type, enabled=(device.type=="cuda")):
                lo = model(clip, mel); loss = lam*crit(lo,ya) + (1-lam)*crit(lo,yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 5.0)
            scaler.step(opt); scaler.update()
            run += loss.item()

        tloss = run/len(tl)
        vloss, vacc, vf1, vauc, _, _, _ = evaluate_fusion(model, vl, crit)
        sched.step(vauc)
        for k,val in zip(hist, [tloss,vloss,vacc,vf1,vauc]): hist[k].append(val)

        score = gap_score_abs(vauc, vloss, tloss, FUS_GAP_PENALTY)
        mark = ""
        if score > best_score:
            best_score, patience_ctr = score, 0
            torch.save(model.state_dict(), best_path); mark = " *best"
        else:
            patience_ctr += 1
        print(f"  Ep {ep:02d}/{FUS_EPOCHS} [{'warm' if not unfrozen else 'joint'}] Tr={tloss:.4f} Val={vloss:.4f} acc={vacc:.4f} auc={vauc:.4f} gap={vloss-tloss:+.4f}{mark}", flush=True)
        if unfrozen and patience_ctr >= FUS_PATIENCE:
            print(f"  Early stop @ {ep}", flush=True); break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    _, tacc, tf1, tauc, yt, yp, _ = evaluate_fusion(model, el, crit)
    print(f"  >> FUSION fold {fold_idx} RAVDESS-TEST acc={tacc:.4f} f1={tf1:.4f} auc={tauc:.4f}", flush=True)

    cl = DataLoader(PairedDataset(crema_df, False), batch_size=FUS_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    _, cacc, cf1, cauc, cyt, cyp, cypr = evaluate_fusion(model, cl, crit)
    print(f"  >> FUSION fold {fold_idx} CREMA-D ZERO-SHOT acc={cacc:.4f} f1={cf1:.4f} auc={cauc:.4f}", flush=True)

    del model; torch.cuda.empty_cache()
    return ({"fold": fold_idx, "ravdess_test_acc": float(tacc), "ravdess_test_f1": float(tf1), "ravdess_test_auc": float(tauc),
             "crema_acc": float(cacc), "crema_f1": float(cf1), "crema_auc": float(cauc)},
            cyt, cyp)

# ================================================================
# RUN
# ================================================================
print("\n=== Building data ===", flush=True)
visual_clip_df = build_visual_clip_df()
visual_all_actors = sorted(int(a) for a in visual_clip_df["actor"].unique())
visual_actor_folds = [visual_all_actors[i*FOLD_SIZE:(i+1)*FOLD_SIZE] for i in range(N_FOLDS)]
print(f"Visual clip_df: {len(visual_clip_df)} clips, {len(visual_all_actors)} actors", flush=True)

audio_clip_df = build_audio_clip_df()
audio_all_actors = sorted(int(a) for a in audio_clip_df["actor"].unique())
audio_actor_folds = [audio_all_actors[i*FOLD_SIZE:(i+1)*FOLD_SIZE] for i in range(N_FOLDS)]
print(f"Audio clip_df: {len(audio_clip_df)} clips, {len(audio_all_actors)} actors", flush=True)

paired_clip_df = build_paired_clip_df()
paired_all_actors = sorted(int(a) for a in paired_clip_df["actor"].unique())
paired_actor_folds = [paired_all_actors[i*FOLD_SIZE:(i+1)*FOLD_SIZE] for i in range(N_FOLDS)]
print(f"Paired clip_df: {len(paired_clip_df)} clips, {len(paired_all_actors)} actors", flush=True)

crema_df = build_crema_clip_df()
print(f"CREMA-D eval clip_df: {len(crema_df)} clips", flush=True)

assert visual_all_actors == audio_all_actors == paired_all_actors == list(range(1, 25)), "actor set mismatch"

print("\n=== STAGE 1: Visual branch (6-fold CV) ===", flush=True)
visual_results = [train_visual_fold(visual_clip_df, visual_all_actors, visual_actor_folds, i) for i in range(N_FOLDS)]

print("\n=== STAGE 2: Audio branch (6-fold CV) ===", flush=True)
audio_results = [train_audio_fold(audio_clip_df, audio_all_actors, audio_actor_folds, i) for i in range(N_FOLDS)]

print("\n=== STAGE 3: Fusion (6-fold CV) + CREMA-D zero-shot per fold ===", flush=True)
fusion_results, all_crema_yt, all_crema_yp = [], [], []
for i in range(N_FOLDS):
    r, cyt, cyp = train_fusion_fold(paired_clip_df, paired_all_actors, paired_actor_folds, i, crema_df)
    fusion_results.append(r); all_crema_yt.append(cyt); all_crema_yp.append(cyp)

pooled_yt = np.concatenate(all_crema_yt)
pooled_yp = np.concatenate(all_crema_yp)
pooled_cm = confusion_matrix(pooled_yt, pooled_yp, labels=list(range(NUM_CLASSES)))
pooled_acc = accuracy_score(pooled_yt, pooled_yp)
pooled_f1 = f1_score(pooled_yt, pooled_yp, average="weighted")

vaccs = np.array([r["test_acc"] for r in visual_results])
aaccs = np.array([r["test_acc"] for r in audio_results])
faccs = np.array([r["ravdess_test_acc"] for r in fusion_results])
caccs = np.array([r["crema_acc"] for r in fusion_results])
cf1s = np.array([r["crema_f1"] for r in fusion_results])
caucs = np.array([r["crema_auc"] for r in fusion_results])

print("\n" + "="*80, flush=True)
print("FINAL SUMMARY (6-class, 6-fold CV, faithful to original notebooks)", flush=True)
print("="*80, flush=True)
print(f"Visual branch (RAVDESS test):  acc={vaccs.mean():.4f} +/- {vaccs.std():.4f}", flush=True)
print(f"Audio branch  (RAVDESS test):  acc={aaccs.mean():.4f} +/- {aaccs.std():.4f}", flush=True)
print(f"Fusion        (RAVDESS test):  acc={faccs.mean():.4f} +/- {faccs.std():.4f}", flush=True)
print(f"Fusion zero-shot on CREMA-D per fold: acc={caccs.mean():.4f} +/- {caccs.std():.4f}, f1={cf1s.mean():.4f}, auc={caucs.mean():.4f}", flush=True)
print(f"Fusion zero-shot on CREMA-D POOLED (all 6 fold models, {len(pooled_yt)} predictions): acc={pooled_acc:.4f} f1={pooled_f1:.4f}", flush=True)
print("Pooled confusion matrix (rows=true, cols=pred):", EMOTION_LABELS, flush=True)
print(pooled_cm, flush=True)

result = {
    "n_folds": N_FOLDS,
    "classes": EMOTION_LABELS,
    "visual_per_fold": visual_results,
    "audio_per_fold": audio_results,
    "fusion_per_fold": fusion_results,
    "visual_acc_mean": float(vaccs.mean()), "visual_acc_std": float(vaccs.std()),
    "audio_acc_mean": float(aaccs.mean()), "audio_acc_std": float(aaccs.std()),
    "fusion_ravdess_acc_mean": float(faccs.mean()), "fusion_ravdess_acc_std": float(faccs.std()),
    "crema_zero_shot_per_fold_acc_mean": float(caccs.mean()), "crema_zero_shot_per_fold_acc_std": float(caccs.std()),
    "crema_zero_shot_pooled": {"accuracy": float(pooled_acc), "f1_weighted": float(pooled_f1),
                                "confusion_matrix": pooled_cm.tolist(), "n_predictions": int(len(pooled_yt))},
    "elapsed_minutes": round((time.time()-t0)/60, 1),
}
with open(os.path.join(RESULTS_DIR, "faithful_result.json"), "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved -> {os.path.join(RESULTS_DIR, 'faithful_result.json')}", flush=True)
print(f"Total elapsed: {result['elapsed_minutes']} min", flush=True)
