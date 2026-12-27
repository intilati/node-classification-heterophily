"""Check COCO boxes and build a small graph per frame. Standard library only."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


def iou(b1, b2):
    x, y, w, h = b1
    a, b, c, d = b2
    across = max(0, min(x + w, a + c) - max(x, a))
    down = max(0, min(y + h, b + d) - max(y, b))
    inter = across * down
    return inter / (w * h + c * d - inter)


def audit(doc, k=2):
    if k < 1:
        raise ValueError("k must be at least 1")

    def index(items):
        if any(type(item.get("id")) is not int for item in items):
            raise ValueError("Image, category and annotation IDs must be integers")
        by_id = {entry["id"]: entry for entry in items}
        if len(by_id) != len(items):
            raise ValueError("Duplicate ID in COCO list")
        return by_id

    images = index(doc["images"])
    for frame in images.values():
        for key in ("width", "height"):
            v = frame.get(key)
            if type(v) is not int or v <= 0:
                raise ValueError(f"Invalid image {key} for {frame['id']}")
    cats = index(doc["categories"])
    anns = index(doc["annotations"])
    flags, grouped, counts = [], defaultdict(list), Counter()

    def flag(iid, aid, reason):
        flags.append({"image": iid, "annotation": aid, "issue": reason})

    for aid, a in anns.items():
        iid, cid = a["image_id"], a["category_id"]

        if (
            type(iid) is not int
            or type(cid) is not int
            or iid not in images
            or cid not in cats
        ):
            flag(iid, aid, "unknown image or category")
            continue
        w, h = images[iid]["width"], images[iid]["height"]
        box = a.get("bbox")
        if not (
            isinstance(box, list)
            and len(box) == 4
            and all(type(v) in (float, int) and math.isfinite(v) for v in box)
        ):
            flag(iid, aid, "invalid bbox format")
            continue
        x, y, bw, bh = box
        if min(bw, bh) <= 0 or min(x, y) < 0 or x + bw > w + 1e-5 or y + bh > h + 1e-5:
            flag(iid, aid, "check boundary or nonpositive area")
            continue
        if a.get("iscrowd", 0):
            flag(iid, aid, "crowd region excluded from object graph")
            continue
        counts[cats[cid]["name"]] += 1
        grouped[iid].append(a)
    graphs = []
    for iid, frame in images.items():
        objects = grouped[iid]
        if not objects:
            flags.append(
                {"image": iid, "issue": "no valid individual boxes, check frame"}
            )
        for a, b in combinations(objects, 2):
            overlap = iou(a["bbox"], b["bbox"])
            if a["category_id"] == b["category_id"] and overlap >= 0.90:
                flags.append(
                    {
                        "image": iid,
                        "pair": [a["id"], b["id"]],
                        "issue": "review possible duplicate",
                        "iou": round(overlap, 4),
                    }
                )
        # Connect box bottom centres in the image plane. Geometry is separate from class IDs.
        nodes, xy = [], {}
        for obj in objects:
            x, y, w, h = obj["bbox"]
            u, v = x + w / 2, y + h
            xy[obj["id"]] = (u, v)
            nodes.append(
                {
                    "id": obj["id"],
                    "target": obj["category_id"],
                    "features": [
                        u / frame["width"],
                        v / frame["height"],
                        w / frame["width"],
                        h / frame["height"],
                    ],
                }
            )
        edges = set()
        for i, center in xy.items():
            ranked = sorted(
                (math.dist(center, point), j) for j, point in xy.items() if i != j
            )
            for _, j in ranked[:k]:
                edges.add(tuple(sorted((i, j))))
        graphs.append({"image_id": iid, "nodes": nodes, "edges": sorted(edges)})
    return {
        "frames": len(images),
        "valid_boxes_by_label": dict(counts),
        "flags": flags,
        "k": k,
        "graphs": graphs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--out", type=Path, default=Path("audit.json"))
    parser.add_argument("--k", type=int, default=2)
    args = parser.parse_args()
    if args.out.resolve() == args.annotations.resolve():
        parser.error("choose an output different from your annotations")
    stats = audit(json.loads(args.annotations.read_text(encoding="utf-8")), args.k)
    args.out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"{stats['frames']} frames, {len(stats['flags'])} items to review")
    print(stats["valid_boxes_by_label"])
