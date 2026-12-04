"""
Standalone Web Image Crawler Script
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Usage:
  # DDG only (default, no key needed)
  python run_crawler.py -c "cat" -c "dog" -n 100

  # Multi-source: DDG + Openverse + Pixabay
  python run_crawler.py -c "cat" -n 300 --sources ddg openverse pixabay

  # Tối đa tất cả nguồn + đa ngôn ngữ (zh, ru, es)
  python run_crawler.py -c "cat" -c "dog" -n 500 \
      --sources ddg openverse bing yandex pixabay flickr \
      --langs zh ru es fr de

  # Nguồn cần API key (đặt trong .env):
  #   PIXABAY_API_KEY=... (đăng ký miễn phí tại pixabay.com/api/docs)
  #   FLICKR_API_KEY=...  (đăng ký miễn phí tại flickr.com/services/api)

Available sources: ddg | openverse | bing | yandex | pixabay | flickr
Available langs  : zh | ru | es | fr | de | ja | ko | ar
"""
import argparse
import asyncio
import os
import sys

# Ensure UTF-8 output encoding for Windows terminal when printing non-ASCII queries (zh, ru, etc.)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


async def main(
    classes: list[str],
    max_per_class: int,
    sources: list[str],
    langs: list[str],
    extra_keywords: list[str],
):
    from dotenv import load_dotenv
    load_dotenv()

    from src.tools.web_crawler import MultiSourceCrawler

    print(f"\n{'='*64}")
    print(f"  WEB IMAGE CRAWLER — MULTI-SOURCE")
    print(f"{'='*64}")
    print(f"  Classes : {classes}")
    print(f"  Max     : {max_per_class} imgs/class")
    print(f"  Sources : {sources}")
    print(f"  Langs   : {langs} (+ English default)")
    print(f"{'='*64}\n")

    crawler = MultiSourceCrawler(
        raw_dir="data/raw",
        sources=sources,
        max_concurrent_downloads=10,
        pixabay_key=os.getenv("PIXABAY_API_KEY", ""),
        flickr_key=os.getenv("FLICKR_API_KEY", ""),
    )

    # Preview queries for first class
    from src.tools.web_crawler import WebImageCrawler, QueryTranslator
    base_q = WebImageCrawler.build_queries(classes[0], extra_keywords)
    all_q = QueryTranslator().build_multilang_queries(classes[0], base_q, langs)
    print("[Preview] Queries generated for first class:")
    for q in all_q:
        print(f"  -> \"{q}\"")
    print()

    results = await crawler.crawl(
        classes=classes,
        max_images_per_class=max_per_class,
        langs=langs,
    )

    print(f"\n{'='*64}")
    print(f"  CRAWL COMPLETE")
    print(f"{'='*64}")
    total = 0
    for r in results:
        print(f"\n  [{r.class_name}]")
        print(f"    Sources      : {sources}")
        print(f"    Queries used : {len(r.queries_used)} (multi-lang)")
        print(f"    Total found  : {r.total_searched} URLs")
        print(f"    Downloaded   : {r.total_downloaded}")
        print(f"    Failed       : {r.total_failed}")
        print(f"    Saved at     : {r.dest_dir}")
        total += r.total_downloaded
    print(f"\n  GRAND TOTAL: {total} images")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Web Image Crawler — Multi-Source + Multi-Language",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-c", "--class-name", dest="classes", action="append",
                        default=[], metavar="CLASS", help="Class to crawl (repeat for multiple)")
    parser.add_argument("-n", "--max-images", type=int, default=100,
                        help="Max images per class (default: 100)")
    parser.add_argument("--sources", nargs="+",
                        default=["ddg", "openverse"],
                        choices=["ddg", "openverse", "bing", "yandex", "pixabay", "flickr"],
                        help="Search sources to use (default: ddg openverse)")
    parser.add_argument("--langs", nargs="+",
                        default=["zh", "ru", "es"],
                        choices=["zh", "ru", "es", "fr", "de", "ja", "ko", "ar"],
                        help="Languages for query expansion (default: zh ru es)")
    parser.add_argument("-k", "--keyword", dest="keywords", action="append",
                        default=[], help="Extra keyword (repeat for multiple)")
    args = parser.parse_args()

    if not args.classes:
        args.classes = ["cat", "dog"]

    asyncio.run(main(args.classes, args.max_images, args.sources, args.langs, args.keywords))
