"""
Crawl sample images for 5 sustainable building material categories.
Step A: 20 images per category (demo run).
Uses Bing search via icrawler. Searches BOTH English and Chinese keywords
for each category and merges results.
"""
from pathlib import Path
from icrawler.builtin import BingImageCrawler

ROOT = Path(__file__).resolve().parent.parent / "raw_data"

CATEGORIES = {
    "bamboo": [
        "bamboo reinforced concrete",
        "bamboo structure construction",
        "竹筋混凝土",
        "竹结构建筑",
    ],
    "biocomposite": [
        "bio-based composite building material",
        "natural fiber composite construction panel",
        "生物基复合材料",
        "植物纤维复合材料 建筑",
    ],
    "geopolymer": [
        "geopolymer concrete",
        "geopolymer construction material",
        "地聚物混凝土",
        "地质聚合物 建筑",
    ],
    "recycled_concrete": [
        "recycled aggregate concrete",
        "recycled concrete construction",
        "再生混凝土",
        "再生骨料混凝土",
    ],
    "pcm": [
        "phase change material building wall",
        "PCM construction material",
        "建筑相变材料",
        "相变储能材料",
    ],
}

PER_KEYWORD = 5  # 4 keywords * 5 = ~20 images per category target


def crawl_one(category: str, keywords: list[str]) -> int:
    out_dir = ROOT / category
    out_dir.mkdir(parents=True, exist_ok=True)
    before = len(list(out_dir.glob("*")))
    for kw in keywords:
        crawler = BingImageCrawler(
            storage={"root_dir": str(out_dir)},
            downloader_threads=4,
            log_level=30,  # WARNING
        )
        crawler.crawl(
            keyword=kw,
            max_num=PER_KEYWORD,
            min_size=(200, 200),
            file_idx_offset="auto",
        )
    after = len(list(out_dir.glob("*")))
    return after - before


if __name__ == "__main__":
    print(f"Output root: {ROOT}\n")
    totals = {}
    for cat, kws in CATEGORIES.items():
        print(f"=== {cat} ===  keywords: {kws}")
        n = crawl_one(cat, kws)
        totals[cat] = n
        print(f"  -> downloaded {n} new files\n")
    print("\n=== SUMMARY ===")
    for cat, n in totals.items():
        print(f"  {cat:20s} {n:4d} images")
    print(f"  {'TOTAL':20s} {sum(totals.values()):4d} images")
