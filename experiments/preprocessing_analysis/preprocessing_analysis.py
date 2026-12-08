# -*- coding: utf-8 -*-
"""Experiment 3: preprocessing analysis of the visual branch.

Recomputes, from the exact preprocessing code used in training
(notebooks/03_fusion_training_ravdess/03_fusion_lightweight_joint_PROPOSED.ipynb),
the numbers reported in Section 5 of the additional-experiments report:

  1. the per-channel range of the normalised input (Table 6);
  2. the final weights of the spatial attention mask, per row band (Table 7),
     including the finding that the clamp to [0, 1] cancels the 1.15 eye/mouth boost;
  3. that colour jitter on 8-bit images saturates at [0, 255] before normalisation.

No dataset or GPU is needed. Run:  python preprocessing_analysis.py
"""
import json
import os

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics, as in the notebook


class EmotionAttentionMask:  # verbatim from the training notebook
    def __init__(self, img_size=224):
        mask = torch.ones(1, img_size, img_size)
        mask[:, :50, :] *= 0.75; mask[:, 190:, :] *= 0.75
        mask[:, 60:105, :] *= 1.15; mask[:, 135:185, :] *= 1.15
        self.mask = mask.clamp(0.0, 1.0)

    def __call__(self, tensor):
        return tensor * self.mask.to(tensor.device)


out = {}

# ---- 1. normalisation range ----
print("1. Normalised range per channel  (x' = (x/255 - mean) / std)")
rng = {}
for ch, m, s in zip("RGB", MEAN, STD):
    lo, hi = (0 - m) / s, (1 - m) / s
    rng[ch] = [round(lo, 4), round(hi, 4)]
    print(f"   {ch}: mean={m} std={s}  min={lo:.4f}  max={hi:.4f}")
# confirm with the real torchvision ops on a black and a white image
for val in (0, 255):
    t = TF.normalize(TF.to_tensor(Image.new("RGB", (8, 8), (val,) * 3)), MEAN, STD)
    print(f"   torchvision check, pixel {val:3d}: " + ", ".join(f"{x:.4f}" for x in t[:, 0, 0].tolist()))
overall = [min(v[0] for v in rng.values()), max(v[1] for v in rng.values())]
print(f"   overall range: [{overall[0]:.2f}, {overall[1]:.2f}]")
out["normalised_range_per_channel"] = rng
out["normalised_range_overall"] = overall

# ---- 2. attention mask ----
print("\n2. Attention mask weights per row band (after clamp to [0, 1])")
mask = EmotionAttentionMask(IMG_SIZE).mask[0]
col = mask[:, 0].numpy()
assert np.all(mask.numpy() == col[:, None]), "mask is constant across the width"
bands, start = [], 0
for r in range(1, IMG_SIZE + 1):
    if r == IMG_SIZE or col[r] != col[start]:
        bands.append({"rows": f"{start}-{r - 1}", "weight": round(float(col[start]), 4)})
        start = r
for b in bands:
    print(f"   rows {b['rows']:>8}: {b['weight']}")
unclamped = torch.ones(IMG_SIZE); unclamped[60:105] *= 1.15
print(f"   eye band before clamp: {unclamped[80].item():.2f}  ->  after clamp: {col[80]:.2f}"
      "  (the 1.15 boost is cancelled)")
out["mask_bands"] = bands
out["eye_mouth_boost_cancelled_by_clamp"] = bool(col[80] == 1.0 and col[150] == 1.0)

# ---- 3. saturation of colour jitter on 8-bit images ----
print("\n3. Colour jitter is clipped to [0, 255] before normalisation")
img = Image.new("RGB", (4, 4), (250, 250, 250))
bright = np.array(TF.adjust_brightness(img, 1.3))[0, 0, 0]
two_tone = np.zeros((4, 4, 3), np.uint8); two_tone[:2] = 5; two_tone[2:] = 250
dark = np.array(TF.adjust_contrast(Image.fromarray(two_tone), 1.3))[0, 0, 0]
print(f"   pixel 250 x brightness 1.3 -> {bright} (not 325)")
print(f"   dark pixel 5 in a 5/250 image x contrast 1.3 -> {dark} (unclipped value would be negative)")
out["jitter_saturates"] = {"250_x_brightness_1.3": int(bright), "5_in_5/250_image_x_contrast_1.3": int(dark)}

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preprocessing_analysis_result.json")
json.dump(out, open(path, "w"), indent=2)
print("\nSaved:", path)
