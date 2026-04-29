"""Generate an HTML preview page (thumbnail wall) for raw_data/."""
from pathlib import Path
import base64
from PIL import Image
import io

ROOT = Path(__file__).resolve().parent.parent / "raw_data"
OUT = ROOT.parent / "preview.html"
THUMB = 220  # thumbnail max side


def to_thumb_data_uri(path: Path, max_side: int = THUMB) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def main():
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>raw_data preview</title>",
        "<style>",
        "body{font-family:-apple-system,Helvetica,Arial,sans-serif;background:#f4f4f4;margin:0;padding:24px}",
        "h2{margin:24px 0 12px;color:#333}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:8px}",
        ".card{background:#fff;border:1px solid #ddd;border-radius:6px;overflow:hidden}",
        ".card img{width:100%;height:160px;object-fit:cover;display:block}",
        ".card .name{font-size:11px;color:#666;padding:4px 6px;text-align:center;font-family:monospace}",
        "</style></head><body>",
        "<h1>raw_data preview (Step A: 20/cat × 5)</h1>",
    ]
    for cat_dir in sorted(ROOT.iterdir()):
        if not cat_dir.is_dir():
            continue
        files = sorted(cat_dir.glob("*"))
        parts.append(f"<h2>{cat_dir.name} ({len(files)})</h2><div class='grid'>")
        for f in files:
            try:
                uri = to_thumb_data_uri(f)
                parts.append(
                    f"<div class='card'><img src='{uri}' alt='{f.name}'><div class='name'>{f.name}</div></div>"
                )
            except Exception as e:
                parts.append(f"<div class='card'><div class='name'>BAD: {f.name}<br>{e}</div></div>")
        parts.append("</div>")
    parts.append("</body></html>")
    OUT.write_text("".join(parts))
    print(f"Preview written to: {OUT}")
    print(f"Size: {OUT.stat().st_size/1024:.1f} KB")


if __name__ == "__main__":
    main()
