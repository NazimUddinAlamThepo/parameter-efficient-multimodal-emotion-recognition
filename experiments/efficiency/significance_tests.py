# -*- coding: utf-8 -*-
"""Paired significance tests across the 6 actor-based folds (same test actors in every compared model).

Reports, per comparison: mean per-fold difference, paired t-test, Wilcoxon signed-rank test
(two-sided; with n=6 its smallest attainable p is 0.03125) and the number of folds improved.
Run:  python significance_tests.py
"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")


def acc(folder, backbone=None):
    rows = [json.loads(l) for l in open(os.path.join(RES, folder, "fold_results.jsonl"))]
    rows = [r for r in rows if backbone is None or r.get("backbone") == backbone]
    rows.sort(key=lambda r: r["fold"])
    assert [r["fold"] for r in rows] == list(range(6)), folder
    return np.array([r["test_acc"] for r in rows])


tests = [
    ("Joint fine-tuning vs frozen fusion (7-class)", acc("fusion_joint"), acc("fusion_light_v2")),
    ("Fusion vs visual only (7-class)", acc("fusion_joint"), acc("visual_crnn")),
    ("Fusion vs audio only (7-class)", acc("fusion_joint"), acc("audio_light_pretrained", "efficientnet_b0")),
    ("Pitch-fused vs baseline fusion (8-class)", acc("fusion_joint_8class_pitch_audio"), acc("fusion_joint_8class")),
    ("Pitch-fused vs baseline audio (8-class)", acc("audio_light_pretrained_8class_pitch", "efficientnet_b0"),
     acc("audio_light_pretrained_8class", "efficientnet_b0")),
    ("EfficientNet-B0 vs MobileNetV3-S audio", acc("audio_light_pretrained", "efficientnet_b0"),
     acc("audio_light_pretrained", "mobilenet_v3_small")),
]
out = []
for name, a, b in tests:
    d = a - b
    t = stats.ttest_rel(a, b)
    w = stats.wilcoxon(a, b) if np.any(d != 0) else None
    r = {"comparison": name, "mean_diff_points": round(100 * d.mean(), 2), "std_diff_points": round(100 * d.std(ddof=1), 2),
         "t_p": round(float(t.pvalue), 4), "wilcoxon_p": round(float(w.pvalue), 4) if w else None,
         "folds_improved": int((d > 0).sum()), "folds_tied": int((d == 0).sum()), "folds_worse": int((d < 0).sum())}
    out.append(r)
    print(f"{name:46s} diff={r['mean_diff_points']:+6.2f} pts (sd {r['std_diff_points']:.2f})  "
          f"t-test p={r['t_p']:.4f}  Wilcoxon p={r['wilcoxon_p']}  improved {r['folds_improved']}/6 "
          f"(tied {r['folds_tied']}, worse {r['folds_worse']})")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "significance_result.json"), "w"), indent=2)
