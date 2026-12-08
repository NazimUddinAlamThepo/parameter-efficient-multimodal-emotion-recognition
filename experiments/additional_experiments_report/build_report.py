import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, KeepTogether)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Additional_Experiments_Report.pdf")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cross_dataset_zeroshot_6class", "faithful_result.json")
DATE = "8 December 2026"
AUTHOR = "Md. Nazim Uddin Alam Thepo"
ROLL = "2003099"

INK, INK2, MUTED, GRID = "#1f1f1e", "#52514e", "#8a8984", "#e4e3df"
NAVY, BLUE = "#0d366b", "#2a78d6"
SEQ = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# ---------------- data ----------------
d = json.load(open(RES))
CLASSES = d["classes"]
cm = np.array(d["crema_zero_shot_pooled"]["confusion_matrix"])
row_tot = cm.sum(1)
recall = np.diag(cm) / row_tot
pooled_acc = d["crema_zero_shot_pooled"]["accuracy"]
assert cm.sum() == 44646 and abs(np.trace(cm) / cm.sum() - pooled_acc) < 1e-12
fp = d["fusion_per_fold"]
crema_fold_acc = [r["crema_acc"] for r in fp]
mean_auc = float(np.mean([r["crema_auc"] for r in fp]))

unseen = [("calm", 269), ("sad", 197), ("angry", 69), ("surprised", 32),
          ("fear", 8), ("disgust", 1), ("happy", 0)]
assert sum(c for _, c in unseen) == 576


def pct(x): return f"{100 * x:.2f}%"


def to_fear(c): return 100 * cm[CLASSES.index(c), CLASSES.index("fear")] / row_tot[CLASSES.index(c)]


R = {c: 100 * recall[i] for i, c in enumerate(CLASSES)}

# ---------------- figures ----------------
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

fig, ax = plt.subplots(figsize=(6.2, 2.15), dpi=220)
labels = [u[0].capitalize() for u in unseen][::-1]
pcts = [100 * u[1] / 576 for u in unseen][::-1]
counts = [u[1] for u in unseen][::-1]
ax.barh(labels, pcts, color=BLUE, height=0.62)
for y, (p, c) in enumerate(zip(pcts, counts)):
    ax.text(p + 0.8, y, f"{p:.1f}%  ({c}/576)", va="center", fontsize=8, color=INK)
ax.set_xlim(0, 60)
ax.set_xlabel("Share of predictions for unseen 'neutral' clips (%)")
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
f1 = os.path.join(HERE, "fig_unseen.png"); fig.savefig(f1); plt.close(fig)

cmap = LinearSegmentedColormap.from_list("seq", SEQ)
norm = cm / row_tot[:, None] * 100
fig, ax = plt.subplots(figsize=(5.4, 4.4), dpi=220)
im = ax.imshow(norm, cmap=cmap, vmin=0, vmax=100)
names = [c.capitalize() for c in CLASSES]
ax.set_xticks(range(6)); ax.set_xticklabels(names)
ax.set_yticks(range(6)); ax.set_yticklabels(names)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class (CREMA-D)")
for i in range(6):
    for j in range(6):
        v = norm[i, j]
        ax.text(j, i, f"{v:.1f}%\n({cm[i, j]})", ha="center", va="center", fontsize=6.8,
                color="white" if v > 45 else INK)
ax.set_xticks(np.arange(-.5, 6), minor=True); ax.set_yticks(np.arange(-.5, 6), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
for s_ in ax.spines.values(): s_.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.outline.set_visible(False)
cb.set_label("% of true-class clips", color=INK2)
fig.tight_layout()
f2 = os.path.join(HERE, "fig_cm.png"); fig.savefig(f2); plt.close(fig)

# ---------------- styles ----------------
ss = getSampleStyleSheet()
base = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9.6, leading=13.4,
                      textColor=colors.HexColor(INK), spaceAfter=5, alignment=TA_JUSTIFY)
small = ParagraphStyle("s", parent=base, fontSize=8.4, leading=11, textColor=colors.HexColor(INK2))
cap = ParagraphStyle("c", parent=small, alignment=TA_CENTER, spaceBefore=2, spaceAfter=10)
h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=13, leading=17, alignment=0,
                    spaceBefore=12, spaceAfter=6, textColor=colors.HexColor(NAVY), keepWithNext=1)
h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=10.4, leading=14, alignment=0,
                    spaceBefore=6, spaceAfter=3, keepWithNext=1)
title = ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=17, leading=22,
                       alignment=TA_CENTER, spaceAfter=4, textColor=colors.HexColor(NAVY))
sub = ParagraphStyle("st", parent=base, alignment=TA_CENTER, fontSize=10, textColor=colors.HexColor(INK2))
abs_st = ParagraphStyle("ab", parent=base, fontSize=9.2, leading=12.8, leftIndent=8, rightIndent=8)
bullet = ParagraphStyle("bl", parent=base, leftIndent=12, bulletIndent=2, spaceAfter=3)
ref_st = ParagraphStyle("rf", parent=base, fontSize=8.6, leading=11.6, leftIndent=16, firstLineIndent=-16,
                        alignment=0, spaceAfter=3)
cell = ParagraphStyle("cell", parent=base, fontSize=8.6, leading=11, spaceAfter=0, alignment=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")


def nb(t): return t.replace("4.5 s", "4.5&nbsp;s").replace("16 kHz", "16&nbsp;kHz").replace("224 × 224", "224&nbsp;×&nbsp;224").replace("6 × 7,441", "6&nbsp;×&nbsp;7,441").replace("[0, ", "[0,&nbsp;").replace("[-1, ", "[-1,&nbsp;").replace("[-2.12, ", "[-2.12,&nbsp;")
def P(t, st=base): return Paragraph(nb(t), st)
def B(t): return Paragraph(nb(t), bullet, bulletText="\u2022")
def KT(*fl): return KeepTogether(list(fl))


def table(rows, widths, bold_last=False):
    data = [[Paragraph(str(c), cellb if r == 0 or (bold_last and r == len(rows) - 1) else cell)
             for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
        ("LINEBELOW", (0, 1), (-1, -2), 0.3, colors.HexColor(GRID)),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.HexColor(INK2)),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f3f2ee")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


class NumberedCanvas(rl_canvas.Canvas):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self._saved = []

    def showPage(self):
        self._saved.append(dict(self.__dict__)); self._startPage()

    def save(self):
        n = len(self._saved)
        for st in self._saved:
            self.__dict__.update(st)
            self.setFont("Helvetica", 7.5); self.setFillColor(colors.HexColor(MUTED))
            self.setStrokeColor(colors.HexColor(GRID)); self.setLineWidth(0.5)
            self.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
            self.drawString(18 * mm, 10 * mm, f"Additional Experiments Report  |  {AUTHOR} (Roll {ROLL})  |  CSE, RUET")
            self.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {self._pageNumber} of {n}")
            super().showPage()
        super().save()


W = A4[0] - 36 * mm
s = []
capT = ParagraphStyle("ct", parent=cap, spaceBefore=6, spaceAfter=4)
kw = ParagraphStyle("kw", parent=abs_st, spaceBefore=2)
EN = "–"


def TBL(n, caption, t): return KT(P(f"<b>Table {n}:</b> {caption}", capT), t, Spacer(1, 8))
def FIG(n, img, caption): return KT(img, P(f"<b>Figure {n}:</b> {caption}", cap))


# ---------------- title block ----------------
s += [P("Additional Experiments Report", title),
      P("Parameter-Efficient Multimodal Emotion Recognition: An Accuracy" + EN + "Complexity "
        "Trade-off Analysis of Audio-Visual Fusion", sub), Spacer(1, 8)]
info = Table([
    [P("<b>Submitted to</b>", cell), P("Md. Sozib Hossain<br/>Assistant Professor<br/>"
                                       "Department of Computer Science &amp; Engineering<br/>"
                                       "Rajshahi University of Engineering &amp; Technology", cell)],
    [P("<b>Submitted by</b>", cell), P(f"{AUTHOR}<br/>Roll: {ROLL}<br/>"
                                       "Department of Computer Science &amp; Engineering, RUET", cell)],
    [P("<b>Date</b>", cell), P(DATE, cell)],
], colWidths=[32 * mm, W - 32 * mm], hAlign="CENTER")
info.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(GRID)),
                          ("LINEBELOW", (0, 0), (-1, -2), 0.3, colors.HexColor(GRID)),
                          ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f3f2ee")),
                          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                          ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
s += [info, Spacer(1, 8)]

# ---------------- abstract ----------------
s.append(P("Abstract", h1))
s.append(P(
    "This report presents three supplementary analyses of the proposed audio-visual emotion recognition model of this "
    f"thesis {EN} a ResNet18+BiGRU visual branch and an EfficientNet-B0+BiGRU audio branch, jointly fine-tuned through a "
    "compact fusion head (<b>17.46M trainable parameters</b>). First, an unseen-emotion experiment passes the RAVDESS "
    "neutral class, which is excluded from the 7-class training protocol, through the six trained fold models; the "
    "resulting 576 predictions are not uniformly distributed, but are assigned predominantly to <b>calm (46.7%)</b> and "
    "<b>sad (34.2%)</b>, and never to happy, indicating a systematic, arousal-driven bias. Second, the proposed "
    "cross-dataset experiment retrains the identical pipeline on the six emotion classes shared by RAVDESS and CREMA-D "
    "and evaluates it on CREMA-D without any further training or fine-tuning. The fusion model reaches "
    f"<b>{pct(d['fusion_ravdess_acc_mean'])} ± {pct(d['fusion_ravdess_acc_std'])} accuracy</b> on unseen RAVDESS actors, "
    f"but <b>{pct(pooled_acc)} accuracy and {mean_auc:.3f} AUC</b> on CREMA-D {EN} a drop of "
    f"{100*(d['fusion_ravdess_acc_mean']-pooled_acc):.1f} points that nevertheless remains well above the 16.67% chance "
    "level, with misclassifications concentrated in the fear class. Third, a preprocessing analysis, verified directly "
    "against the notebook code, documents the normalisation ranges, the construction of the spatial attention mask and "
    "the handling of out-of-range pixel values, and identifies that the intended eye/mouth emphasis of the mask is "
    f"cancelled by a clamp operation {EN} a finding reported here explicitly, rather than omitted.", abs_st))
s.append(P("<b>Keywords:</b> Unseen Emotion, Cross-Dataset Generalisation, Zero-Shot Evaluation, Preprocessing "
           "Analysis, RAVDESS, CREMA-D, Actor-Independent Evaluation.", kw))

# ---------------- 1. introduction ----------------
s.append(P("1. Introduction", h1))
s.append(P("The main results of this thesis report the accuracy of the proposed model under an actor-independent "
           "protocol on RAVDESS and CREMA-D. Those results do not, however, show how the model behaves on an emotion "
           "it was never trained on, whether it generalises to a second dataset without retraining, or exactly how its "
           "visual input is preprocessed. This report addresses these three questions, using the same notebooks and "
           "trained models whose results are reported in the thesis; no architecture or training setting was changed, "
           "except where an objective explicitly requires it. The objectives of this report are as follows:"))
s += [B("<b>Objective 1 (Unseen Emotion Experiment):</b> to test the model with an emotion class not included in the "
        "training dataset, and to report the prediction distribution, in order to identify any consistent class-wise "
        "prediction tendency or bias."),
      B("<b>Objective 2 (Proposed Experiment):</b> to train the model on the six emotion classes of the first dataset "
        "(RAVDESS) that are also present in the second dataset (CREMA-D), and to validate it on the second dataset "
        "without further training or fine-tuning, in order to evaluate its cross-dataset generalisation ability."),
      B("<b>Objective 3 (Preprocessing Analysis):</b> to explain how the input images are normalised (original and final "
        "pixel ranges), how the mask is generated and applied (which regions are retained and which are removed), and "
        "how pixel values outside the 8-bit range of 0" + EN + "255 are handled.")]
s.append(P("The common experimental setup is described in Section 2. The unseen-emotion, cross-dataset and "
           "preprocessing analyses are presented in Sections 3, 4 and 5 respectively, and Section 6 concludes the "
           "report."))

# ---------------- 2. common setup ----------------
s.append(P("2. Experimental Setup", h1))
s.append(P("2.1 Datasets", h2))
s.append(P("Two publicly released, third-party research datasets are used in this report; both are summarised in "
           "Table 1."))
s.append(TBL(1, "Datasets used in this report", table([
    ["", "RAVDESS [1]", "CREMA-D [2]"],
    ["Actors", "24 (12 male, 12 female)", "91 (48 male, 43 female)"],
    ["Emotions", "neutral, calm, happy, sad, angry, fearful, disgust, surprised (8)",
     "anger, disgust, fear, happy, neutral, sad (6)"],
    ["Clips used", "Audio-visual speech: 192 per emotion, 96 for neutral",
     "7,441 clips with both audio and extracted face frames"],
    ["Role in this report", "Training and in-dataset testing (Sections 3" + EN + "4)", "Zero-shot test set only (Section 4)"]],
    [26 * mm, 74 * mm, 74 * mm])))
s.append(P("2.2 Model and Evaluation Protocol", h2))
s += [B("<b>Model.</b> The proposed joint-fusion model of the thesis is used throughout. The visual branch encodes six "
        "sampled face frames per clip with ResNet18 [3], followed by a bidirectional GRU; the audio branch encodes a "
        "128-band log-mel spectrogram (4.5 s, 16 kHz) with EfficientNet-B0 [4], followed by a bidirectional GRU, with "
        "SpecAugment [5] applied during training. The two embeddings are concatenated and classified by a compact fusion "
        "head. Both backbones are first warmed up frozen and then jointly fine-tuned, with checkpoints selected by the "
        "gap-aware criterion described in the thesis."),
      B("<b>Protocol.</b> On RAVDESS, actor-based 6-fold cross-validation is used. In each fold, 4 actors form the test "
        "set, the next 4 form the validation set and the remaining 16 are used for training, so that no test actor is "
        "seen during either training or checkpoint selection."),
      B("<b>Metrics.</b> Accuracy, weighted F1-score and macro one-vs-rest ROC-AUC are reported. As in the thesis, AUC "
        "is regarded as the most informative metric, since it is not threshold-dependent and is more stable than raw "
        "accuracy on small per-fold test sets. Fold-level results are reported as mean ± standard deviation across the "
        "6 folds; pooled results combine the predictions of all folds.")]

# ---------------- 3. experiment 1 ----------------
s.append(P("3. Experiment 1: Unseen Emotion", h1))
s.append(P("3.1 Method", h2))
s.append(P("The 7-class protocol of the thesis trains the model on calm, happy, sad, angry, fear, disgust and surprised. "
           "The neutral class is excluded from this protocol, since RAVDESS records it only at normal intensity (no "
           "strong variant), and it therefore has half as many clips as every other class (96 vs. 192); it consequently "
           "constitutes a genuinely unseen emotion for the trained models. All <b>96 neutral clips</b> (24 actors) were "
           "passed through each of the <b>6 trained fold models</b> without any retraining, giving <b>576 predictions</b> "
           "in total. Since the model has no neutral output, every prediction is necessarily assigned to one of the 7 "
           "known classes. The resulting distribution is presented in Table 2 and Figure 1."))
s.append(TBL(2, "Prediction distribution for unseen neutral clips (fusion model, RAVDESS, 6 fold models × 96 clips)",
             table([["Predicted as", "Count", "Share"]] +
                   [[n.capitalize(), f"{c} / 576", f"{100 * c / 576:.1f}%"] for n, c in unseen],
                   [50 * mm, 35 * mm, 30 * mm])))
s.append(FIG(1, Image(f1, width=W * 0.66, height=W * 0.66 * 2.15 / 6.2),
             "Prediction distribution for the unseen neutral class, fusion model, pooled across 6 folds "
             "(576 predictions)."))
s.append(P("3.2 Results and Discussion", h2))
s += [B("The predictions are far from uniformly distributed, as a uniform assignment would give 14.3% per class. "
        "<b>Calm</b> acts as the dominant attractor class (46.7%), followed by <b>sad</b> (34.2%); together, these two "
        "classes receive 80.9% of all predictions."),
      B("<b>Happy is never predicted</b> (0 of 576), and fear and disgust together receive only 1.6% of predictions."),
      B("This behaviour is consistent with the acoustic and visual character of neutral expressions: flat pitch, low "
        "vocal energy and little facial movement, i.e. low arousal. The model therefore maps neutral to the nearest "
        "low-arousal known classes, calm and sad, and avoids the high-arousal, positive-valence class happy. The bias "
        "is systematic and follows arousal similarity, rather than reflecting random guessing.")]

# ---------------- 4. experiment 2 ----------------
s.append(P("4. Experiment 2 (Proposed): Cross-Dataset Generalisation", h1))
s.append(P("4.1 Method", h2))
s += [B("<b>Classes.</b> Only the six emotions present in both datasets are retained: angry, disgust, fear, happy, "
        "neutral and sad. The RAVDESS classes calm and surprised, which have no counterpart in CREMA-D, are excluded "
        "from training, leaving 1,056 RAVDESS clips from 24 actors."),
      B("<b>Training.</b> The visual, audio and fusion stages were retrained from the same thesis notebooks, with an "
        "identical architecture, hyperparameters, augmentation, two-phase schedule, checkpoint-selection criterion and "
        "6-fold protocol (Section 2.2). The class list is the only change. The complete pipeline required 10.8 hours "
        "of training on a single GPU."),
      B("<b>Zero-shot evaluation.</b> Each fold's final fusion model was then evaluated on all <b>7,441 CREMA-D clips</b> "
        "(91 actors, none seen during training), giving 6 × 7,441 = <b>44,646 predictions</b>. No CREMA-D data was used "
        "for training, validation or tuning, and the preprocessing was kept identical to that of RAVDESS "
        f"{EN} including the 4.5 s audio window, rather than the duration refit used for the thesis's own CREMA-D "
        f"results {EN} so that the evaluation is strictly zero-shot.")]
s.append(P("4.2 Results", h2))
s.append(P("The in-dataset and cross-dataset accuracies are presented in Table 3 and the per-fold results in Table 4. "
           "The pooled zero-shot confusion matrix is shown in Figure 2, and the corresponding per-class recall in "
           "Table 5."))
s.append(TBL(3, "In-dataset and zero-shot cross-dataset accuracy (6 shared classes, 6-fold actor-independent CV)", table([
    ["Model (6 classes)", "Test data", "Accuracy (mean ± std, 6 folds)"],
    ["Visual branch", "RAVDESS (unseen actors)", f"{pct(d['visual_acc_mean'])} ± {pct(d['visual_acc_std'])}"],
    ["Audio branch", "RAVDESS (unseen actors)", f"{pct(d['audio_acc_mean'])} ± {pct(d['audio_acc_std'])}"],
    ["Fusion (proposed)", "RAVDESS (unseen actors)", f"{pct(d['fusion_ravdess_acc_mean'])} ± {pct(d['fusion_ravdess_acc_std'])}"],
    ["Fusion (proposed)", "<b>CREMA-D, zero-shot</b>",
     f"<b>{pct(d['crema_zero_shot_per_fold_acc_mean'])} ± {pct(d['crema_zero_shot_per_fold_acc_std'])}</b>"]],
    [42 * mm, 52 * mm, 62 * mm])))
s.append(TBL(4, "Per-fold fusion results on RAVDESS test actors and zero-shot on CREMA-D. The pooled CREMA-D row "
                "combines all 44,646 predictions", table(
    [["Fold", "Test actors", "RAVDESS acc.", "CREMA-D acc.", "CREMA-D F1 (w)", "CREMA-D AUC"]] +
    [[str(r["fold"] + 1), f"{4*r['fold']+1}{EN}{4*r['fold']+4}", pct(r["ravdess_test_acc"]),
      pct(r["crema_acc"]), f"{r['crema_f1']:.3f}", f"{r['crema_auc']:.3f}"] for r in fp] +
    [["Pooled", "all", f"{pct(d['fusion_ravdess_acc_mean'])} (mean)", pct(pooled_acc),
      f"{d['crema_zero_shot_pooled']['f1_weighted']:.3f}", f"{mean_auc:.3f} (mean)"]],
    [15 * mm, 22 * mm, 30 * mm, 27 * mm, 28 * mm, 28 * mm], bold_last=True)))
s.append(FIG(2, Image(f2, width=W * 0.66, height=W * 0.66 * 4.4 / 5.4),
             "Confusion matrix, fusion model, zero-shot on CREMA-D (6 classes, pooled across 6 fold models). Each cell "
             "gives the percentage of the true class, with the clip count in brackets."))
s.append(TBL(5, "Per-class recall, fusion model, zero-shot on CREMA-D", table(
    [["True class", "Clips (×6 models)", "Correct", "Recall", "Most common wrong prediction"]] +
    [[CLASSES[i].capitalize(), f"{row_tot[i]:,}", f"{cm[i,i]:,}", f"{100*recall[i]:.1f}%",
      (lambda j: f"{CLASSES[j]} ({100*cm[i,j]/row_tot[i]:.1f}%)")(
          max((j for j in range(6) if j != i), key=lambda j: cm[i, j]))] for i in range(6)],
    [26 * mm, 32 * mm, 22 * mm, 20 * mm, 50 * mm])))
s.append(P("4.3 Discussion", h2))
s += [B(f"Accuracy decreases from <b>{pct(d['fusion_ravdess_acc_mean'])}</b> on unseen RAVDESS actors to "
        f"<b>{pct(pooled_acc)}</b> on CREMA-D, a drop of {100*(d['fusion_ravdess_acc_mean']-pooled_acc):.1f} points "
        f"(Table 3). The zero-shot accuracy nevertheless remains {pooled_acc/(1/6):.1f} times the 16.67% chance level, "
        f"and the mean AUC of {mean_auc:.2f} indicates that the predicted probabilities still carry substantial emotion "
        "information."),
      B(f"The result is stable across folds: CREMA-D accuracy ranges only from {100*min(crema_fold_acc):.1f}% to "
        f"{100*max(crema_fold_acc):.1f}% (standard deviation {100*d['crema_zero_shot_per_fold_acc_std']:.1f}%, Table 4). "
        "The drop is therefore attributable to the change of dataset, rather than to any particular train/test split."),
      B(f"Under domain shift, <b>fear acts as a default class</b> (Figure 2): {to_fear('angry'):.1f}% of angry, "
        f"{to_fear('sad'):.1f}% of sad and {to_fear('neutral'):.1f}% of neutral clips are predicted as fear. "
        f"Happy ({R['happy']:.1f}%), fear ({R['fear']:.1f}%) and disgust ({R['disgust']:.1f}%) transfer best, whereas "
        f"angry ({R['angry']:.1f}%), sad ({R['sad']:.1f}%) and neutral ({R['neutral']:.1f}%) transfer worst (Table 5)."),
      B("For comparison, the thesis reports 82.25% accuracy on CREMA-D when the same recipe is <b>retrained on "
        "CREMA-D</b>. This is not a strictly controlled comparison, since that result uses a single actor-disjoint split "
        "rather than the zero-shot protocol used here; it is included because the gap to "
        f"{pct(pooled_acc)} indicates how much of the model's performance depends on learning the actors, recording "
        "conditions and acting style of the target dataset. The 24 RAVDESS actors are evidently insufficient for full "
        "generalisation to the 91 CREMA-D actors.")]

# ---------------- 5. preprocessing ----------------
s.append(P("5. Experiment 3: Preprocessing Analysis (Visual Branch)", h1))
s.append(P("All statements in this section were verified directly against the code of <i>01_visual_branch.ipynb</i>, "
           "and the pixel-range behaviour was additionally confirmed by executing the operations. For each face frame, "
           "the evaluation pipeline applies, in order: resizing to 256 px, CLAHE contrast enhancement [6], "
           "centre-cropping to 224 × 224, conversion to a tensor, ImageNet normalisation and, finally, the attention "
           "mask. During training, the centre crop is replaced by a random crop, and random horizontal flipping, "
           f"rotation (±5°), brightness and contrast jitter (0.7{EN}1.3×), saturation jitter (0.9{EN}1.1×), hue jitter "
           "and occasional random erasing are added."))
s.append(P("5.1 Normalisation", h2))
s.append(P("Frames are stored as 8-bit RGB images, so the original pixel range is <b>[0, 255]</b>. <i>TF.to_tensor</i> "
           "divides every value by 255, giving <b>[0, 1]</b>. <i>TF.normalize</i> then computes x' = (x - mean) / std for "
           "each channel, with mean = (0.485, 0.456, 0.406) and std = (0.229, 0.224, 0.225) "
           f"{EN} the ImageNet [7] statistics with which the ResNet18 backbone was pretrained. The final range is "
           "therefore not [-1, 1], but differs per channel, as presented in Table 6."))
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
s.append(TBL(6, "Final normalised range per channel (overall approximately [-2.12, 2.64])",
             table([["Channel", "Mean", "Std", "Min (pixel 0)", "Max (pixel 255)"]] +
                   [[ch, f"{m}", f"{sd}", f"{(0-m)/sd:.4f}", f"{(1-m)/sd:.4f}"] for ch, m, sd in zip("RGB", mean, std)],
                   [25 * mm, 22 * mm, 22 * mm, 32 * mm, 32 * mm])))
s.append(P("The audio branch is normalised separately: each log-mel spectrogram is standardised (z-scored) using its "
           "own mean and standard deviation."))
s.append(P("5.2 Masking", h2))
s.append(P("The mask (<i>EmotionAttentionMask</i>) is a fixed, hand-designed 224 × 224 weight map, identical for every "
           "frame; it is neither learned nor based on detected facial landmarks. It is initialised to ones; the top and "
           "bottom strips are then multiplied by 0.75, and two horizontal bands intended to cover the eyes and the mouth "
           "are multiplied by 1.15. The mask is subsequently clamped to [0, 1] and multiplied element-wise with the "
           "image tensor <b>after</b> normalisation. The resulting weights are listed in Table 7."))
s.append(TBL(7, "Spatial attention mask regions (each weight applies across the full image width)",
             table([["Rows (of 224)", "Intended region", "Code factor", "Final weight after clamp"],
                    [f"0{EN}49", "forehead / hair / background", "0.75", "0.75 (down-weighted)"],
                    [f"50{EN}59", "brow area", "1.0", "1.0"],
                    [f"60{EN}104", "eyes", "1.15", "1.0 (boost cancelled)"],
                    [f"105{EN}134", "nose / cheeks", "1.0", "1.0"],
                    [f"135{EN}184", "mouth", "1.15", "1.0 (boost cancelled)"],
                    [f"185{EN}189", "lower lip / chin", "1.0", "1.0"],
                    [f"190{EN}223", "chin / neck / background", "0.75", "0.75 (down-weighted)"]],
                   [26 * mm, 52 * mm, 24 * mm, 52 * mm])))
s += [B("<b>Retained and removed regions.</b> No pixel is removed or set to zero; all regions are retained. The top "
        "50 and bottom 34 rows contribute at 75% strength. Since the mask multiplies normalised values, a weight of 0.75 "
        "moves those pixels towards the dataset mean colour, reducing their contrast rather than removing them."),
      B("<b>Implementation finding.</b> Because the clamp to [0, 1] is applied after the 1.15 boost, the eye and mouth "
        f"bands end up at exactly 1.0 {EN} the same weight as the unmasked regions. In practice, the mask therefore only "
        "suppresses the top and bottom strips, and the intended eye/mouth emphasis has no effect. All results reported "
        "in the thesis were obtained with this behaviour; it is reported here explicitly, rather than omitted.")]
s.append(P("5.3 Pixel Values Outside the 8-bit Range", h2))
s.append(P("Every operation that can push a pixel value out of range is applied to the 8-bit image, before "
           "normalisation:"))
s += [B("<b>CLAHE</b> (OpenCV, applied to the L channel in LAB colour space) takes and returns uint8 images, and "
        "OpenCV uses saturating arithmetic, so its output remains within [0, 255]."),
      B("<b>Brightness, contrast, saturation and hue jitter</b> (torchvision on PIL images) compute in floating point "
        "and clip back to [0, 255] on conversion to uint8. This was verified directly: a pixel value of 250 with a "
        "brightness factor of 1.3 would become 325, but the output is <b>255</b>; values that would fall below 0 "
        "become <b>0</b>."),
      B("<b>Rotation</b> fills the empty corners with 0 (black), which lies inside the valid range."),
      B("<b>Conclusion.</b> Values above 255 or below 0 are therefore <b>clipped (saturated) to the valid range in "
        "image space, before</b> tensor conversion and normalisation. The network consequently never receives a value "
        "outside the per-channel range given in Table 6. Random erasing is the only operation applied after "
        "normalisation, and it writes the value 0, which lies inside that range.")]

# ---------------- 6. conclusion ----------------
s.append(P("6. Conclusion", h1))
s.append(P(
    "This report has examined three aspects of the proposed model beyond the headline results of the thesis. When "
    "presented with an emotion it was never trained on, the model does not guess randomly, but assigns neutral to the "
    "closest low-arousal classes, calm and sad. When the unchanged training pipeline is evaluated on a second dataset "
    f"without fine-tuning, accuracy falls from {pct(d['fusion_ravdess_acc_mean'])} to {pct(pooled_acc)}, with errors "
    "concentrated in the fear class; emotion information clearly transfers, well above the 16.67% chance level, but "
    "the model depends heavily on the characteristics of its training corpus. The preprocessing pipeline is "
    "numerically safe: out-of-range pixel values are clipped before normalisation, and the normalised input remains "
    f"within approximately [-2.12, 2.64]. One implementation issue was identified {EN} the clamp in the attention mask "
    "cancels the intended eye/mouth emphasis. The most direct next steps are to correct the ordering of the mask "
    "operations, and to train on more than one corpus or apply domain adaptation, in order to narrow the "
    "cross-dataset gap."))

# ---------------- references ----------------
s.append(P("References", h1))
refs = [
    "S. R. Livingstone and F. A. Russo, \"The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): "
    "A dynamic, multimodal set of facial and vocal expressions in North American English,\" <i>PLOS ONE</i>, "
    "vol. 13, no. 5, p. e0196391, 2018.",
    "H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova, and R. Verma, \"CREMA-D: Crowd-sourced emotional "
    f"multimodal actors dataset,\" <i>IEEE Transactions on Affective Computing</i>, vol. 5, no. 4, pp. 377{EN}390, 2014.",
    "K. He, X. Zhang, S. Ren, and J. Sun, \"Deep residual learning for image recognition,\" in <i>Proc. IEEE "
    f"Conference on Computer Vision and Pattern Recognition (CVPR)</i>, 2016, pp. 770{EN}778.",
    "M. Tan and Q. Le, \"EfficientNet: Rethinking model scaling for convolutional neural networks,\" in <i>Proc. 36th "
    f"International Conference on Machine Learning (ICML)</i>, 2019, pp. 6105{EN}6114.",
    "D. S. Park, W. Chan, Y. Zhang, C.-C. Chiu, B. Zoph, E. D. Cubuk, and Q. V. Le, \"SpecAugment: A simple data "
    f"augmentation method for automatic speech recognition,\" in <i>Proc. Interspeech</i>, 2019, pp. 2613{EN}2617.",
    "K. Zuiderveld, \"Contrast limited adaptive histogram equalization,\" in <i>Graphics Gems IV</i>, P. S. Heckbert, "
    f"Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474{EN}485.",
    "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, \"ImageNet: A large-scale hierarchical image "
    f"database,\" in <i>Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)</i>, 2009, pp. 248{EN}255.",
]
for i, r in enumerate(refs, 1):
    s.append(Paragraph(f"[{i}]&nbsp;&nbsp;{r}", ref_st))

doc = SimpleDocTemplate(OUT_PDF, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                        topMargin=16 * mm, bottomMargin=20 * mm,
                        title="Additional Experiments Report", author=AUTHOR,
                        subject="Unseen emotion, cross-dataset generalisation and preprocessing analysis")
doc.build(s, canvasmaker=NumberedCanvas)
print("wrote", OUT_PDF)
