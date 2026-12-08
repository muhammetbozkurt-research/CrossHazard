"""
prepare_data.py - 4 SINIFLI VERSİYON
Hasar seviyeleri: no-damage, minor-damage, major-damage, destroyed
"""

import os, json, re, argparse
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from collections import defaultdict

DISASTER_MAP = {
    "hurricane-harvey"    : "hurricane",
    "hurricane-florence"  : "hurricane",
    "hurricane-michael"   : "hurricane",
    "hurricane-matthew"   : "hurricane",
    "palu-tsunami"        : "tsunami",
    "sunda-tsunami"       : "tsunami",
    "santa-rosa-wildfire" : "wildfire",
    "woolsey-fire"        : "wildfire",
    "carr-fire"           : "wildfire",
    "socal-fire"          : "wildfire",
    "portugal-wildfire"   : "wildfire",
    "pinery-bushfire"     : "wildfire",
    "midwest-flooding"    : "flood",
    "nepal-flooding"      : "flood",
    "joplin-tornado"      : "tornado",
    "moore-tornado"       : "tornado",
    "tuscaloosa-tornado"  : "tornado",
    "mexico-earthquake"   : "earthquake",
    "guatemala-volcano"   : "volcano",
    "lower-puna-volcano"  : "volcano",
}

# 4 sınıf
DAMAGE_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]

CROP_SIZE   = 224
MIN_SAMPLES = 30  # 4 sınıf olduğu için daha düşük threshold

def get_disaster_type(filename):
    fname = str(filename).lower()
    for prefix, dtype in DISASTER_MAP.items():
        if prefix in fname:
            return dtype
    return "unknown"

def parse_wkt_polygon(wkt_str):
    try:
        nums = re.findall(r'[-+]?\d*\.?\d+', wkt_str)
        coords = []
        for i in range(0, len(nums) - 1, 2):
            coords.append((float(nums[i]), float(nums[i+1])))
        return coords
    except:
        return []

def crop_building(image, coords, pad=8):
    if not coords or len(coords) < 3:
        return None
    try:
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        x1 = max(0, int(min(xs)) - pad)
        y1 = max(0, int(min(ys)) - pad)
        x2 = min(image.width,  int(max(xs)) + pad)
        y2 = min(image.height, int(max(ys)) + pad)
        if x2 - x1 < 5 or y2 - y1 < 5:
            return None
        return image.crop((x1, y1, x2, y2)).resize(
            (CROP_SIZE, CROP_SIZE), Image.LANCZOS)
    except:
        return None

def process_xbd(xbd_dir, output_dir, max_per_class=500):
    xbd_dir    = Path(xbd_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images_dict = {}
    labels_dict = {}

    for png in xbd_dir.rglob("*post_disaster.png"):
        key = png.stem.replace("_post_disaster", "")
        images_dict[key] = png

    for jsn in xbd_dir.rglob("*post_disaster.json"):
        key = jsn.stem.replace("_post_disaster", "")
        labels_dict[key] = jsn

    print(f"Bulunan: {len(images_dict)} görüntü, {len(labels_dict)} etiket")

    # counts[disaster_type][damage_class] = count
    counts  = defaultdict(lambda: defaultdict(int))
    skipped = 0

    for key, label_path in tqdm(labels_dict.items(), desc="İşleniyor"):
        if key not in images_dict:
            skipped += 1
            continue

        dtype = get_disaster_type(key)
        if dtype == "unknown":
            skipped += 1
            continue

        try:
            with open(label_path) as f:
                data = json.load(f)
        except:
            continue

        features = data.get("features", {}).get("xy", [])
        if not features:
            continue

        try:
            img = Image.open(images_dict[key]).convert("RGB")
        except:
            continue

        for feat in features:
            props   = feat.get("properties", {})
            subtype = props.get("subtype", "")
            if subtype not in DAMAGE_CLASSES:
                continue

            if counts[dtype][subtype] >= max_per_class:
                continue

            wkt    = feat.get("wkt", "")
            coords = parse_wkt_polygon(wkt)
            if not coords:
                continue

            crop = crop_building(img, coords)
            if crop is None:
                continue

            out_dir = output_dir / dtype / subtype
            out_dir.mkdir(parents=True, exist_ok=True)
            idx = counts[dtype][subtype]
            crop.save(out_dir / f"{key}_{idx:04d}.jpg", "JPEG", quality=90)
            counts[dtype][subtype] += 1

    # Özet
    print("\n" + "="*70)
    print("VERİ HAZIRLAMA ÖZETI — 4 SINIFLI")
    print("="*70)
    print(f"{'Afet':15s} | {'no-damage':>10} | {'minor':>8} | {'major':>8} | {'destroyed':>10} | {'Toplam':>8}")
    print("-"*70)

    valid = []
    total = 0
    for dtype in sorted(counts.keys()):
        nd  = counts[dtype].get("no-damage", 0)
        mn  = counts[dtype].get("minor-damage", 0)
        mj  = counts[dtype].get("major-damage", 0)
        ds  = counts[dtype].get("destroyed", 0)
        t   = nd + mn + mj + ds
        total += t
        ok  = "✅" if all(x >= MIN_SAMPLES for x in [nd, mn, mj, ds]) else "⚠️"
        print(f"  {dtype:13s} | {nd:>10} | {mn:>8} | {mj:>8} | {ds:>10} | {t:>8}  {ok}")
        if t >= MIN_SAMPLES * 4:
            valid.append(dtype)

    print(f"\nToplam    : {total} görüntü")
    print(f"Geçerli   : {valid}")
    print(f"Atlanan   : {skipped} dosya")

    with open(output_dir / "dataset_summary.json", "w") as f:
        json.dump({
            "mode": "4-class",
            "classes": DAMAGE_CLASSES,
            "counts": {k: dict(v) for k, v in counts.items()},
            "valid_disasters": valid,
            "total": total
        }, f, indent=2)

    return valid

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xbd_dir",       default="data/xbd")
    ap.add_argument("--output_dir",    default="data/processed")
    ap.add_argument("--max_per_class", type=int, default=500)
    args = ap.parse_args()
    process_xbd(args.xbd_dir, args.output_dir, args.max_per_class)

if __name__ == "__main__":
    main()
