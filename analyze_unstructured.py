"""
analyze_unstructured.py
───────────────────────
Diagnostic harness for the `UnstructuredFileLoader` stage of the ingestion
pipeline. Runs the EXACT same loader configuration as `ingestion.py`
(strategy="fast", mode="elements"), but adds:

  • per-file wall-clock timing
  • element-type histogram (Title / NarrativeText / Table / ListItem / …)
  • character + metadata sample for the first element of each file
  • aggregate totals (files, elements, chars, time)

Run:
    python analyze_unstructured.py
    python analyze_unstructured.py --dir ./dummy_data/PDFs
    python analyze_unstructured.py --strategy hi_res     # OCR / layout model
    python analyze_unstructured.py --verbose             # enable unstructured's own logs
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import Counter
from pathlib import Path

from langchain_community.document_loaders import UnstructuredFileLoader


def analyze(data_dir: Path, strategy: str, mode: str, verbose: bool) -> None:
    if verbose:
        # Surface unstructured's internal pipeline logs (partitioning,
        # layout detection, OCR fallbacks, etc.)
        logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
        logging.getLogger("unstructured").setLevel(logging.DEBUG)
        logging.getLogger("pdfminer").setLevel(logging.WARNING)  # very noisy

    pdfs = sorted(p for p in data_dir.rglob("*.pdf") if not p.name.startswith("~"))
    if not pdfs:
        print(f"No PDFs found under {data_dir}")
        return

    print(f"\n=== UnstructuredFileLoader pipeline analysis ===")
    print(f"  dir       : {data_dir}")
    print(f"  strategy  : {strategy}")
    print(f"  mode      : {mode}")
    print(f"  files     : {len(pdfs)}")
    print("-" * 78)
    print(f"{'file':<55} {'elems':>6} {'chars':>8} {'sec':>7}")
    print("-" * 78)

    grand_elems = 0
    grand_chars = 0
    grand_time = 0.0
    grand_types: Counter[str] = Counter()
    per_file_types: dict[str, Counter[str]] = {}

    for pdf in pdfs:
        loader = UnstructuredFileLoader(
            str(pdf),
            mode=mode,
            strategy=strategy,
        )
        t0 = time.perf_counter()
        try:
            docs = loader.load()
        except Exception as exc:
            print(f"{pdf.name[:55]:<55}   ERROR: {exc}")
            continue
        dt = time.perf_counter() - t0

        chars = sum(len(d.page_content) for d in docs)
        types = Counter(d.metadata.get("category", "Unknown") for d in docs)

        grand_elems += len(docs)
        grand_chars += chars
        grand_time += dt
        grand_types.update(types)
        per_file_types[pdf.name] = types

        print(f"{pdf.name[:55]:<55} {len(docs):>6} {chars:>8} {dt:>7.2f}")

    print("-" * 78)
    print(f"{'TOTAL':<55} {grand_elems:>6} {grand_chars:>8} {grand_time:>7.2f}")

    print("\n=== Element-type histogram (across all files) ===")
    # ASCII-only bars: Windows cp1252 console can't render block glyphs.
    scale = max(1, grand_elems // 40)
    for t, n in grand_types.most_common():
        bar = "#" * min(40, n // scale)
        pct = (n / grand_elems * 100) if grand_elems else 0
        print(f"  {t:<20} {n:>6} ({pct:5.1f}%)  {bar}")

    print("\n=== Per-file element categories ===")
    for fname, types in per_file_types.items():
        breakdown = ", ".join(f"{t}={n}" for t, n in types.most_common())
        print(f"  {fname}")
        print(f"      {breakdown}")

    # Show the very first element of the very first file as a sample so the
    # user can see what an unstructured `Document` actually looks like.
    print("\n=== Sample: first element of first file ===")
    first_pdf = pdfs[0]
    sample_docs = UnstructuredFileLoader(
        str(first_pdf), mode=mode, strategy=strategy
    ).load()
    if sample_docs:
        d = sample_docs[0]
        print(f"  source   : {d.metadata.get('source')}")
        print(f"  category : {d.metadata.get('category')}")
        print(f"  page#    : {d.metadata.get('page_number')}")
        print(f"  metadata : {list(d.metadata.keys())}")
        snippet = d.page_content[:300].replace("\n", " ")
        print(f"  content  : {snippet!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="./dummy_data/PDFs", type=Path)
    ap.add_argument("--strategy", default="fast", choices=["fast", "hi_res", "ocr_only", "auto"])
    ap.add_argument("--mode", default="elements", choices=["single", "elements", "paged"])
    ap.add_argument("--verbose", action="store_true", help="enable unstructured internal logs")
    args = ap.parse_args()
    analyze(args.dir.resolve(), args.strategy, args.mode, args.verbose)


if __name__ == "__main__":
    main()
