"""Redraw the data-driven result figures at their exact printed size (A4, 1in margins)."""
import json, os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.metrics import confusion_matrix

RES = r"D:\Academic\Thesis\results"
FIG = r"D:\Academic\Thesis\MER_Thesis_Book\chapters\figures"
BACKUP = os.path.join(FIG, "_pre_print_backup")
TW = 6.27  # LaTeX \textwidth in inches; figures are drawn at their printed width so 1pt here = 1pt on paper

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5, "savefig.dpi": 300,
    "axes.linewidth": 0.8,
})

L7 = ["calm", "happy", "sad", "angry", "fear", "disgust", "surprised"]
L8 = ["neutral", "calm", "happy", "sad", "angry", "fear", "disgust", "surprised"]
L6C = ["angry", "disgust", "fear", "happy", "neutral", "sad"]


def load(folder, backbone=None):
    rows = [json.loads(l) for l in open(os.path.join(RES, folder, "fold_results.jsonl"))]
    return [r for r in rows if backbone is None or r.get("backbone") == backbone]


def save(fig, name):
    os.makedirs(BACKUP, exist_ok=True)
    dst = os.path.join(FIG, name)
    if os.path.exists(dst) and not os.path.exists(os.path.join(BACKUP, name)):
        shutil.copy2(dst, os.path.join(BACKUP, name))
    fig.savefig(dst, dpi=300)
    plt.close(fig)
    print("wrote", name)


def pad_to(arr, n):
    arr = np.asarray(arr, dtype=float)
    return arr[:n] if len(arr) >= n else np.concatenate([arr, np.full(n - len(arr), arr[-1])])


def loss_curves(rows, unfreeze_x, title, name):
    n = max(len(r["history"]["train_loss"]) for r in rows)
    tr = np.stack([pad_to(r["history"]["train_loss"], n) for r in rows])
    va = np.stack([pad_to(r["history"]["val_loss"], n) for r in rows])
    ep = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(TW, 3.5), constrained_layout=True)
    for m, c, lab in ((tr, "steelblue", "Train loss (mean)"), (va, "tomato", "Validation loss (mean)")):
        mu, sd = m.mean(0), m.std(0)
        ax.plot(ep, mu, color=c, lw=1.8, label=lab)
        ax.fill_between(ep, mu - sd, mu + sd, color=c, alpha=0.2, lw=0)
    ax.axvline(unfreeze_x, color="gray", ls="--", lw=1, label="Backbone unfreeze")
    ax.set_title(title)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.grid(alpha=0.3); ax.legend(loc="upper right", framealpha=0.9)
    save(fig, name)


def conf_mat(rows, labels, title, name, width=5.0):
    yt = sum((r["y_true"] for r in rows), []); yp = sum((r["y_pred"] for r in rows), [])
    cm = confusion_matrix(yt, yp, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(width, width * 0.8), constrained_layout=True)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels,
                annot_kws={"size": 9}, cbar_kws={"shrink": 0.9}, ax=ax)
    ax.set_title(title.format(n=f"{len(yt):,}"))
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.tick_params(axis="x", rotation=30); ax.tick_params(axis="y", rotation=0)
    for t in ax.get_xticklabels(): t.set_ha("right")
    save(fig, name)
    return cm


# ---- training curves (pad-with-last-value mean ± std, as in the notebooks) ----
loss_curves(load("audio_light_pretrained", "efficientnet_b0"), 5.5,
            "Audio branch (EfficientNet-B0 + BiGRU), RAVDESS 7-class", "audio_branch_training_curves.png")
loss_curves(load("visual_crnn"), 6,
            "Visual branch (ResNet18 + BiGRU), RAVDESS 7-class", "visual_branch_training_curves.png")
loss_curves(load("fusion_joint"), 4,
            "Joint fusion (proposed), RAVDESS 7-class", "fusion_joint_training_curves.png")
loss_curves(load("visual_crnn_8class"), 6,
            "Visual branch (ResNet18 + BiGRU), RAVDESS 8-class", "visual_8class_training_curves.png")
loss_curves(load("audio_light_pretrained_8class"), 5.5,
            "Audio branch (EfficientNet-B0 + BiGRU), RAVDESS 8-class", "audio_8class_training_curves.png")
loss_curves(load("fusion_joint_8class"), 4,
            "Joint fusion (proposed), RAVDESS 8-class", "fusion_8class_training_curves.png")

# ---- confusion matrices (pooled across folds) ----
conf_mat(load("audio_light_pretrained", "efficientnet_b0"), L7,
         "Audio branch, pooled confusion matrix ({n} clips)", "audio_branch_confusion_matrix.png")
conf_mat(load("visual_crnn"), L7, "Visual branch, pooled confusion matrix ({n} clips)",
         "visual_branch_confusion_matrix.png")
cm_f = conf_mat(load("fusion_joint"), L7, "Joint fusion, pooled confusion matrix ({n} clips)",
                "fusion_joint_confusion_matrix.png")
assert list(cm_f.diagonal()) == [169, 173, 115, 157, 132, 176, 145]
conf_mat(load("fusion_crema"), L6C, "CREMA-D joint fusion, confusion matrix ({n} test clips)",
         "fusion_crema_confusion_matrix.png", width=4.6)

# ---- per-fold results ----
rows = load("fusion_joint")
acc = np.array([r["test_acc"] for r in rows]); auc = np.array([r["test_auc"] for r in rows])
gap = np.array([r["overfit_gap"] for r in rows])
fig, axes = plt.subplots(1, 3, figsize=(TW, 2.7), constrained_layout=True)
folds = [f"F{i}" for i in range(len(rows))]
for ax, v, c, t in ((axes[0], acc, "mediumseagreen", "Test accuracy"), (axes[1], auc, "mediumpurple", "Test AUC"),
                    (axes[2], gap, "darkorange", "Overfitting gap\n(val - train loss)")):
    ax.bar(folds, v, color=c, alpha=0.8)
    ax.axhline(v.mean(), color="black", ls="--", lw=1, label=f"mean={v.mean():.3f}\nstd={v.std():.3f}")
    ax.set_title(t, fontsize=9.5); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right" if v.mean() > 0 else "lower left", framealpha=0.9)
    ax.tick_params(labelsize=8.5)
axes[2].axhline(0, color="black", lw=0.6)
fig.suptitle("Proposed fusion model (joint fine-tuning): per-fold RAVDESS results", fontsize=10, fontweight="bold")
assert f"{acc.mean():.3f}" == "0.794" and f"{auc.mean():.3f}" == "0.972"
save(fig, "fusion_joint_kfold_results.png")

# ---- parameter-count comparison ----
fig, ax = plt.subplots(figsize=(TW, 3.6), constrained_layout=True)
y = [2, 1, 0]
ax.barh(y[0], 17.46, color="#16a34a", height=0.42)
ax.text(18.6, y[0], "17.46M (verified)", va="center", color="#16a34a", fontweight="bold", fontsize=9)
ax.barh(y[1], 11.03, color="#2563eb", height=0.42)
ax.barh(y[1], 48.86 - 11.03, left=11.03, color="#2563eb", alpha=0.35, hatch="//", edgecolor="#2563eb", height=0.42, lw=0.8)
ax.text(50.0, y[1], "11.03M verified (CNNs only)\n+ 37.83M if 2x Transformer encoder\nassumed ($d_{ff}$=2048 not stated)",
        va="center", color="#2563eb", fontsize=8)
ax.barh(y[2], 56.24, color="#dc2626", height=0.42)
ax.barh(y[2], 8.0, left=56.24, color="#dc2626", alpha=0.3, hatch="//", edgecolor="#dc2626", height=0.42, lw=0.8)
ax.annotate("", xy=(68.0, y[2]), xytext=(64.6, y[2]), arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5))
ax.text(69.0, y[2], "\u226556.24M verified LOWER BOUND\n(3D kernels + attention/\nfusion/metric-loss modules\nnot included, not reported\nby authors)",
        va="center", color="#dc2626", fontsize=8)
ax.set_yticks(y)
ax.set_yticklabels(["Proposed model\n(fully verified)", "Ghaleb et al. (MATER)\nCNN backbones + Transformers",
                    "Mocanu et al. (base paper)\n2D-equivalent backbones"])
ax.set_xlim(0, 130); ax.set_ylim(-0.6, 2.6)
ax.set_xticks(range(0, 101, 20)); ax.spines["bottom"].set_bounds(0, 100)
ax.set_xlabel("Trainable parameters (millions)", x=100 / 130 / 2, ha="center")
fig.suptitle("Parameter count: proposed model vs. reviewed literature", fontsize=10, fontweight="bold")
ax.grid(axis="x", alpha=0.3)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(color="gray", label="Verified (computed from stated/standard architecture)"),
                   Patch(facecolor="lightgray", hatch="//", edgecolor="gray",
                         label="Not verified (unstated detail assumed, or true value known to be higher)")],
          loc="upper center", bbox_to_anchor=(0.42, -0.2), fontsize=7.8, frameon=False)
save(fig, "param_count_comparison.png")
