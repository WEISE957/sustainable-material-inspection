"""
Convert YOLO segmentation labels (polygon points) to YOLO detection bboxes.
Each label line: `class_id x1 y1 x2 y2 ...` (polygon, normalized) becomes
`class_id cx cy w h` (bbox, normalized).
"""
from pathlib import Path
import shutil

SRC = Path("/Users/liuzhixin/Desktop/BT-657/system/datasets/crack-seg")
DST = Path("/Users/liuzhixin/Desktop/BT-657/system/datasets/crack-det")


def polygons_to_bbox(parts: list[float]) -> tuple[float, float, float, float]:
    xs = parts[0::2]
    ys = parts[1::2]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = max(x2 - x1, 1e-6)
    h = max(y2 - y1, 1e-6)
    return cx, cy, w, h


def convert_label_file(src: Path, dst: Path):
    out_lines = []
    for line in src.read_text().strip().split("\n"):
        if not line.strip():
            continue
        toks = line.split()
        cls = toks[0]
        coords = list(map(float, toks[1:]))
        if len(coords) < 6 or len(coords) % 2 != 0:
            continue
        cx, cy, w, h = polygons_to_bbox(coords)
        out_lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    dst.write_text("\n".join(out_lines))


def main():
    DST.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        # symlink images dir (saves space)
        img_src = SRC / "images" / split
        img_dst = DST / "images" / split
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        if img_dst.exists() or img_dst.is_symlink():
            img_dst.unlink()
        img_dst.symlink_to(img_src)

        # convert labels
        lbl_src_dir = SRC / "labels" / split
        lbl_dst_dir = DST / "labels" / split
        lbl_dst_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        for lbl in lbl_src_dir.glob("*.txt"):
            convert_label_file(lbl, lbl_dst_dir / lbl.name)
            n += 1
        print(f"{split}: converted {n} label files")
    print(f"Output: {DST}")


if __name__ == "__main__":
    main()
