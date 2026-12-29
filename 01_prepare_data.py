"""Convert the NEU-DET repo (VOC XML) into a YOLO detection dataset with a fixed stratified split.

The original repository is only READ. Everything is written to --out.

Repo layout (siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection):
  IMAGES/ + ANNOTATIONS/                       ~1770 images
  Validation_Images/ + Validation_Annotations/  30 images (5/class) held out by the repo author
Both pools are merged (1800 images) and re-split, because a 30-image test set is far too small
for per-class / per-size evaluation. The repo's own split is recorded in the manifest.

Usage:
  python 01_prepare_data.py --repo /path/to/NEU-DET-Steel-Surface-Defect-Detection --out data/neu_yolo
"""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

from common import CLASSES, class_from_stem, norm_class, save_json

IMG_EXT = {".jpg", ".jpeg", ".bmp", ".png", ".tif", ".tiff"}
POOLS = [("IMAGES", "ANNOTATIONS", "repo_train"), ("Validation_Images", "Validation_Annotations", "repo_holdout")]


def find_dir(root: Path, name: str):
    for p in [root / name] + list(root.rglob(name)):
        if p.is_dir():
            return p
    return None


def parse_xml(path):
    root = ET.parse(path).getroot()
    size = root.find("size")
    xml_wh = (int(float(size.find("width").text)), int(float(size.find("height").text))) if size is not None else None
    objs = []
    for o in root.findall("object"):
        bb = o.find("bndbox")
        objs.append({"raw_name": o.find("name").text,
                     "xmin": float(bb.find("xmin").text), "ymin": float(bb.find("ymin").text),
                     "xmax": float(bb.find("xmax").text), "ymax": float(bb.find("ymax").text)})
    return xml_wh, objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default="data/neu_yolo")
    ap.add_argument("--split", default="0.7,0.15,0.15", help="train,val,test fractions")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    repo, out = Path(args.repo), Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    issues, rows, images = [], [], {}

    for img_dir_name, ann_dir_name, pool in POOLS:
        img_dir, ann_dir = find_dir(repo, img_dir_name), find_dir(repo, ann_dir_name)
        if img_dir is None or ann_dir is None:
            issues.append(f"missing folder pair {img_dir_name}/{ann_dir_name}")
            continue
        imgs = {p.stem: p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT}
        xmls = {p.stem: p for p in ann_dir.rglob("*.xml")}
        for stem in sorted(set(imgs) - set(xmls)):
            issues.append(f"{pool}: image without xml: {stem}")
        for stem in sorted(set(xmls) - set(imgs)):
            issues.append(f"{pool}: xml without image: {stem}")
        for stem in sorted(set(imgs) & set(xmls)):
            if stem in images:
                issues.append(f"duplicate stem across pools: {stem}")
                continue
            with Image.open(imgs[stem]) as im:
                W, H = im.size
                mode = im.mode
            xml_wh, objs = parse_xml(xmls[stem])
            if xml_wh and xml_wh != (W, H):
                issues.append(f"{stem}: xml size {xml_wh} != image size {(W, H)} (image size used)")
            labels, seen = [], set()
            for o in objs:
                cls = norm_class(o["raw_name"])
                if cls is None:
                    issues.append(f"{stem}: unknown class name '{o['raw_name']}' (box dropped)")
                    continue
                x1, y1 = max(0.0, o["xmin"]), max(0.0, o["ymin"])
                x2, y2 = min(float(W), o["xmax"]), min(float(H), o["ymax"])
                if (x1, y1, x2, y2) != (o["xmin"], o["ymin"], o["xmax"], o["ymax"]):
                    issues.append(f"{stem}: box clipped to image bounds")
                if x2 - x1 < 1 or y2 - y1 < 1:
                    issues.append(f"{stem}: degenerate box dropped {o}")
                    continue
                key = (cls, round(x1), round(y1), round(x2), round(y2))
                if key in seen:
                    issues.append(f"{stem}: exact duplicate box dropped")
                    continue
                seen.add(key)
                labels.append((cls, x1, y1, x2, y2))
            if not labels:
                issues.append(f"{stem}: no valid boxes (image kept as background)")
            maj = Counter(l[0] for l in labels).most_common(1)
            img_cls = maj[0][0] if maj else class_from_stem(stem)
            fn_cls = class_from_stem(stem)
            if fn_cls and fn_cls != img_cls:
                issues.append(f"{stem}: filename class {fn_cls} != box majority {img_cls}")
            images[stem] = {"path": imgs[stem], "W": W, "H": H, "mode": mode, "pool": pool,
                            "img_cls": img_cls or "unknown", "labels": labels}

    # ---- stratified split by image class ----
    fr = [float(x) for x in args.split.split(",")]
    by_cls = defaultdict(list)
    for stem, d in images.items():
        by_cls[d["img_cls"]].append(stem)
    rng = random.Random(args.seed)
    split_of = {}
    for cls in sorted(by_cls):
        stems = sorted(by_cls[cls])
        rng.shuffle(stems)
        n = len(stems)
        n_tr, n_va = round(n * fr[0]), round(n * fr[1])
        for i, s in enumerate(stems):
            split_of[s] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")

    # ---- write YOLO files (copies; originals untouched) ----
    lists = defaultdict(list)
    for stem, d in sorted(images.items()):
        dst = out / "images" / (stem + d["path"].suffix.lower())
        if not dst.exists():
            shutil.copy2(d["path"], dst)
        W, H = d["W"], d["H"]
        with open(out / "labels" / f"{stem}.txt", "w") as f:
            for cls, x1, y1, x2, y2 in d["labels"]:
                f.write(f"{CLASSES.index(cls)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                        f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
                rows.append({"stem": stem, "split": split_of[stem], "pool": d["pool"], "img_cls": d["img_cls"],
                             "cls": cls, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "img_w": W, "img_h": H})
        lists[split_of[stem]].append(str(dst.resolve()))

    for sp in ["train", "val", "test"]:
        (out / f"{sp}.txt").write_text("\n".join(sorted(lists[sp])) + "\n")
        (out / f"{sp}_stems.txt").write_text("\n".join(sorted(Path(p).stem for p in lists[sp])) + "\n")

    yaml = (f"path: {out.resolve()}\ntrain: {(out / 'train.txt').resolve()}\nval: {(out / 'val.txt').resolve()}\n"
            f"test: {(out / 'test.txt').resolve()}\nnc: {len(CLASSES)}\nnames:\n" +
            "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    (out / "neu_det.yaml").write_text(yaml)
    pd.DataFrame(rows).to_csv(out / "boxes_manifest.csv", index=False)
    (out / "data_issues.txt").write_text("\n".join(issues) + "\n")

    summary = {
        "n_images": len(images), "n_boxes": len(rows),
        "images_per_split": {k: len(v) for k, v in lists.items()},
        "images_per_split_class": {sp: dict(Counter(images[Path(p).stem]["img_cls"] for p in lists[sp]))
                                   for sp in lists},
        "image_sizes": dict(Counter(f"{d['W']}x{d['H']}" for d in images.values())),
        "image_modes": dict(Counter(d["mode"] for d in images.values())),
        "n_issues": len(issues), "split_fractions": fr, "split_seed": args.seed,
    }
    save_json(summary, out / "prepare_summary.json")
    print(pd.Series(summary["images_per_split"]))
    print(f"{len(images)} images, {len(rows)} boxes, {len(issues)} issues -> {out/'data_issues.txt'}")


if __name__ == "__main__":
    main()
