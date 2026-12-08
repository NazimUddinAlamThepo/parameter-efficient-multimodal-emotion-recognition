# -*- coding: utf-8 -*-
"""Parameter, FLOP and latency measurement of the proposed 7-class fusion model.

The model classes are copied verbatim from
notebooks/03_fusion_training_ravdess/03_fusion_lightweight_joint_PROPOSED.ipynb
(via experiments/cross_dataset_zeroshot_6class/cross_dataset_faithful.py).
Weights are random: parameter counts, FLOPs and latency do not depend on weight values.

Input per clip: 6 face frames (6, 3, 224, 224) and a 3-channel log-mel spectrogram
(3, 128, 282) = 4.5 s at 16 kHz, hop 256.
Run:  python efficiency_measurement.py
"""
import json
import os
import platform
import statistics
import time

import torch
import torch.nn as nn
import torchvision.models as tvm
from torch.utils.flop_counter import FlopCounterMode
from torchvision.models import resnet18

NUM_CLASSES = 7
FUSION_HIDDEN, INPUT_DROPOUT, DROPOUT = 128, 0.4, 0.5


class VisualCRNNFusion(nn.Module):
    def __init__(self, gru_hidden=128, dropout=0.45, feat_dropout=0.35):
        super().__init__()
        b = resnet18(weights=None)
        self.conv1, self.bn1, self.relu, self.maxpool = b.conv1, b.bn1, b.relu, b.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = b.layer1, b.layer2, b.layer3, b.layer4
        self.avgpool = b.avgpool; self.feat_dim = b.fc.in_features
        self.feat_dropout = nn.Dropout(feat_dropout)
        self.gru = nn.GRU(self.feat_dim, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout); self.classifier = nn.Linear(gru_hidden * 2, NUM_CLASSES)

    def _feat(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return self.avgpool(x).flatten(1)

    def embed(self, x):
        B, T, C, H, W = x.shape
        f = self._feat(x.view(B * T, C, H, W)).view(B, T, self.feat_dim)
        g, _ = self.gru(self.feat_dropout(f))
        return g.mean(1)


class EffAudioNetFusion(nn.Module):
    def __init__(self, gru_hidden=192, dropout=0.4):
        super().__init__()
        self.features = tvm.efficientnet_b0(weights=None).features
        with torch.no_grad():
            self.feat_dim = self.features(torch.zeros(1, 3, 128, 282)).shape[1]
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))
        self.gru = nn.GRU(self.feat_dim, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(gru_hidden * 2, 1); self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(gru_hidden * 2, NUM_CLASSES)

    def embed(self, x):
        f = self.features(x); f = self.freq_pool(f).squeeze(2).transpose(1, 2)
        g, _ = self.gru(f); w = torch.softmax(self.attn(g), 1)
        return (g * w).sum(1)


class JointFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = VisualCRNNFusion(); self.audio = EffAudioNetFusion()
        self.head = nn.Sequential(nn.Dropout(INPUT_DROPOUT), nn.Linear(256 + 384, FUSION_HIDDEN), nn.ReLU(),
                                  nn.Dropout(DROPOUT), nn.Linear(FUSION_HIDDEN, NUM_CLASSES))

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

    def forward(self, clip, mel):
        return self.head(torch.cat([self.visual.embed(clip), self.audio.embed(mel)], dim=1))


def count(mod, trainable_only=False):
    return sum(p.numel() for p in mod.parameters() if p.requires_grad or not trainable_only)


def latency_ms(model, clip, mel, n_warm=10, n_runs=50):
    sync = torch.cuda.synchronize if clip.is_cuda else (lambda: None)
    with torch.inference_mode():
        for _ in range(n_warm): model(clip, mel)
        sync(); ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter(); model(clip, mel); sync(); ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


torch.manual_seed(42)
model = JointFusion().eval()
out = {}

# ---- parameters ----
clf = count(model.visual.classifier) + count(model.audio.classifier)
out["params_total"] = count(model)
out["params_visual_branch"] = count(model.visual)
out["params_audio_branch"] = count(model.audio)
out["params_fusion_head"] = count(model.head)
out["params_unused_branch_classifiers"] = clf
out["params_inference_path"] = count(model) - clf
model.freeze_backbones(); model.unfreeze_late()
out["params_updated_in_joint_finetuning"] = count(model, trainable_only=True)
for p in model.parameters(): p.requires_grad = True

# ---- FLOPs (one clip; FlopCounterMode counts a multiply-add as 2 FLOPs) ----
clip, mel = torch.randn(1, 6, 3, 224, 224), torch.randn(1, 3, 128, 282)
with torch.inference_mode():
    fc = FlopCounterMode(display=False)
    with fc: model(clip, mel)
    out["gflops_per_clip"] = round(fc.get_total_flops() / 1e9, 3)
    fv = FlopCounterMode(display=False)
    with fv: model.visual.embed(clip)
    out["gflops_visual_branch"] = round(fv.get_total_flops() / 1e9, 3)
    fa = FlopCounterMode(display=False)
    with fa: model.audio.embed(mel)
    out["gflops_audio_branch"] = round(fa.get_total_flops() / 1e9, 3)

# ---- latency (batch 1, median of 50 runs after 10 warm-up runs) ----
torch.set_num_threads(os.cpu_count())
out["cpu"] = platform.processor() or platform.machine()
out["latency_ms_cpu_fp32"] = round(latency_ms(model, clip, mel), 1)
if torch.cuda.is_available():
    m = model.cuda(); c, a = clip.cuda(), mel.cuda()
    out["gpu"] = torch.cuda.get_device_name(0)
    out["latency_ms_gpu_fp32"] = round(latency_ms(m, c, a), 2)
    with torch.autocast("cuda", dtype=torch.float16):
        out["latency_ms_gpu_fp16_autocast"] = round(latency_ms(m, c, a), 2)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(): m(c, a)
    out["peak_gpu_memory_mb_inference"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
out["torch"] = torch.__version__

for k, v in out.items():
    print(f"{k:38s} {v:,}" if isinstance(v, int) else f"{k:38s} {v}")
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "efficiency_result.json")
json.dump(out, open(path, "w"), indent=2)
print("Saved:", path)
