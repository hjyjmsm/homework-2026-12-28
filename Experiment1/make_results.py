"""Produce the final deliverables: noisy label list + a preview figure."""
import json, os
from collections import Counter, defaultdict

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs")
IMG = os.path.join(ROOT, "Experiment1", "Experiment1_Image")

scores = pd.read_csv(os.path.join(OUT, "clip_full_scores.csv"))
top = scores.head(50).copy()

# independent check: the ImageNet synset id in the filename
meta = json.load(open(os.path.join(ROOT, "Experiment1", "experiment_1_infos.json"), encoding="utf-8"))
grp = defaultdict(Counter)
for m in meta:
    fn = m.get("image_name") or m.get("filename")
    grp[fn.split("_")[0]][m.get("label") or m.get("annotation_cls")] += 1
syn_true = {k: v.most_common(1)[0][0] for k, v in grp.items()}

rows = []
for _, r in top.iterrows():
    syn_label = syn_true[r.image_name.split("_")[0]]
    true_label = r.clip_top1 if r.clip_top1 == syn_label else syn_label
    rows.append({
        "image_name": r.image_name,
        "annotated_label": r.label,
        "true_label": true_label,
        "p_annotated": float(f"{r.p_annotated:.6g}"),
        "margin": round(float(r.margin), 3),
        "agree_clip_synset": r.clip_top1 == syn_label,
    })
final = pd.DataFrame(rows)
final.to_csv(os.path.join(OUT, "noisy_labels.csv"), index=False, encoding="utf-8-sig")
final.to_json(os.path.join(OUT, "noisy_labels.json"), orient="records", force_ascii=False, indent=2)

# ---------- summary ----------
sel = scores.head(50)
rest = scores.iloc[50:]
print("flagged 50 : margin in [%.2f, %.2f]" % (sel.margin.min(), sel.margin.max()))
print("kept  391 : margin in [%.2f, %.2f]" % (rest.margin.min(), rest.margin.max()))
print("gap between the two groups: %.2f" % (rest.margin.min() - sel.margin.max()))
print("mean p(annotated): flagged %.2e / kept %.3f"
      % (sel.p_annotated.mean(), rest.p_annotated.mean()))
print("labels recovered without synset check: %d/50" % int(sel.clip_top1.eq(
    [syn_true[i.split('_')[0]] for i in sel.image_name]).sum()))
print("\nnoisy labels come from a narrow set of classes:")
print(final.annotated_label.value_counts().head(6).to_string())
print("\nannotated -> true label pairs (top):")
print((final.annotated_label + "  ->  " + final.true_label).value_counts().head(5).to_string())

# ---------- preview figure ----------
picks = ["n02111277_6971.JPEG", "n03208938_5977.JPEG", "n03854065_64701.JPEG",
         "n02951358_11450.JPEG", "n07753275_1559.JPEG", "n04548362_5947.JPEG"]
picks = [p for p in picks if p in set(final.image_name)][:6]
if not picks:
    picks = list(final.image_name[:6])
d = final.set_index("image_name")
try:
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    fontb = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 15)
except OSError:
    font = fontb = ImageFont.load_default()

W, H, cap = 200, 200, 62
cols = 3
rows_n = (len(picks) + cols - 1) // cols
canvas = Image.new("RGB", (cols * W, rows_n * (H + cap)), "white")
dr = ImageDraw.Draw(canvas)
for i, name in enumerate(picks):
    im = Image.open(os.path.join(IMG, name)).convert("RGB").resize((W, H))
    x, y = (i % cols) * W, (i // cols) * (H + cap)
    canvas.paste(im, (x, y))
    r = d.loc[name]
    dr.text((x + 4, y + H + 4), "annotated: " + r.annotated_label[:26],
            fill=(180, 20, 20), font=font)
    dr.text((x + 4, y + H + 22), "true: " + r.true_label[:30], fill=(20, 110, 40), font=font)
    dr.text((x + 4, y + H + 40), f"margin {r.margin:.1f}", fill=(90, 90, 90), font=font)
canvas.save(os.path.join(OUT, "examples.png"))
print("\nsaved noisy_labels.csv / .json / examples.png ->", OUT)
