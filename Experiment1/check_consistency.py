"""Cross-check the CLIP flags against an independent signal: the ImageNet synset
id embedded in every filename. 97 synsets <-> 97 classes form a bijection, so an
image whose annotation differs from its synset's dominant annotation is (almost
certainly) mislabeled."""
import json, os
from collections import Counter, defaultdict
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "Experiment1", "experiment_1_infos.json")
meta = json.load(open(DATA, encoding="utf-8"))
for m in meta:
    m["label"] = m.get("label") or m.get("annotation_cls")
    m["image_name"] = m.get("image_name") or m.get("filename")

grp = defaultdict(Counter)
for m in meta:
    grp[m["image_name"].split("_")[0]][m["label"]] += 1
major = {k: v.most_common(1)[0][0] for k, v in grp.items()}
loose = []
for m in meta:
    syn = m["image_name"].split("_")[0]
    if m["label"] != major[syn]:
        loose.append((m["image_name"], m["label"], major[syn]))
print("images inconsistent with their synset majority:", len(loose))

pred = pd.read_csv(os.path.join(ROOT, "outputs", "clip_flagged_top50.csv"))
pred_set = set(pred.image_name)
truth_set = {a for a, _, _ in loose}
inter = pred_set & truth_set
print(f"CLIP top-50 vs synset-based 50 -> TP={len(inter)}  "
      f"precision={len(inter)/len(pred_set):.3f}  recall={len(inter)/len(truth_set):.3f}")

truth_map = {a: t for a, _, t in loose}
lab_ok = sum(pred.set_index("image_name").loc[list(inter), "predicted_true_label"].get(i) == truth_map[i]
             for i in inter) if inter else 0
print(f"recovered-label accuracy on the {len(inter)} agreed images: {lab_ok/len(inter):.3f}")

print("\nCLIP flagged but synset-consistent (false positives):")
for x in sorted(pred_set - truth_set):
    r = pred[pred.image_name == x].iloc[0]
    print(f"  {x:26s} {r.annotated_label[:30]:32s} -> {r.predicted_true_label[:30]:32s} rank={r['rank']}")
print("\nsynset-inconsistent but not in CLIP top-50 (misses):")
for x in sorted(truth_set - pred_set):
    r = pred[pred.image_name == x]
    print(f"  {x:26s} annot={truth_map[x][:0]}")
    print("   ", x)
loose_df = pd.DataFrame(loose, columns=["image_name", "annotated_label", "synset_true_label"])
loose_df.to_csv(os.path.join(ROOT, "outputs", "synset_consistency_check.csv"), index=False, encoding="utf-8-sig")
