"""Preview figure: examples of detected noisy labels + score separation chart."""
import json, os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs")
IMG = os.path.join(ROOT, "Experiment1", "Experiment1_Image")

scores = pd.read_csv(os.path.join(OUT, "clip_full_scores.csv"))
final = pd.read_csv(os.path.join(OUT, "noisy_labels.csv")).set_index("image_name")
FLAG = set(final.index)

picks = [n for n in ["n02111277_6971.JPEG", "n03208938_5977.JPEG", "n03854065_64701.JPEG",
                     "n02951358_11450.JPEG", "n07753275_1559.JPEG", "n02965783_17390.JPEG"]
         if n in FLAG]
if len(picks) < 6:
    picks += [n for n in final.index[:6] if n not in picks]
picks = picks[:6]


def font(size, bold=False):
    p = "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"
    try:
        return ImageFont.truetype(p, size)
    except OSError:
        return ImageFont.load_default()


f_lab, f_txt = font(13, True), font(13)


def fit(draw, text, f, maxw, fallback=""):
    if draw.textlength(text, font=f) <= maxw:
        return text
    while text and draw.textlength(text + "...", font=f) > maxw:
        text = text[:-1]
    return (text + "...") if text else fallback


W, H, CAP = 220, 210, 84
cols, gap = 3, 8
rows_n = (len(picks) + cols - 1) // cols
canvas = Image.new("RGB", (cols * (W + gap) + gap, rows_n * (H + CAP + gap) + gap), (250, 250, 250))
dr = ImageDraw.Draw(canvas)
for i, name in enumerate(picks):
    im = Image.open(os.path.join(IMG, name)).convert("RGB")
    im.thumbnail((W, H))
    x = gap + (i % cols) * (W + gap)
    y = gap + (i // cols) * (H + CAP + gap)
    canvas.paste(im, (x + (W - im.width) // 2, y + (H - im.height) // 2))
    dr.rectangle([x, y, x + W - 1, y + H + CAP - 1], outline=(205, 205, 205))
    r = final.loc[name]
    ty = y + H + 4
    dr.text((x + 5, ty), "annotated:", fill=(170, 30, 30), font=f_lab)
    dr.text((x + 5, ty + 15), fit(dr, str(r.annotated_label), f_txt, W - 10),
            fill=(120, 20, 20), font=f_txt)
    dr.text((x + 5, ty + 30), "true label:", fill=(20, 110, 50), font=f_lab)
    dr.text((x + 5, ty + 45), fit(dr, str(r.true_label), f_txt, W - 10),
            fill=(15, 90, 40), font=f_txt)
    dr.text((x + 5, ty + 62), f"margin {r.margin:.1f}", fill=(110, 110, 110), font=f_txt)
canvas.save(os.path.join(OUT, "examples.png"))

# ---- separation of the confidence score ----
fig, ax = plt.subplots(figsize=(6.6, 3.2), dpi=200)
m = scores.margin.values
ax.hist(m[50:], bins=40, color="#4C7EBF", alpha=.85, label="kept (391)")
ax.hist(m[:50], bins=40, color="#D0553B", alpha=.95, label="flagged (50)")
ax.axvline(-10.08, ls="--", lw=1, color="#333")
ax.set_xlabel("margin = log P(annotated) - max log P(other class)")
ax.set_ylabel("#images")
ax.set_yscale("log")
ax.legend(frameon=False)
ax.set_title("CLIP confidence separates the two groups cleanly", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "score_distribution.png"))
print("saved examples.png / score_distribution.png")
