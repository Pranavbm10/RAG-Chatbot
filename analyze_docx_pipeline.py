"""
analyze_docx_pipeline.py
────────────────────────
Deep-dive analyzer for the DOCX ingestion pipeline. Runs the same partitioner
`ingestion.load_docx_documents()` uses (via a lean helper — avoids importing
Streamlit) and reports:

  1. Per-file breakdown: element count, char count, parse time, category mix
  2. Corpus-wide element-type histogram
  3. Chunk-size distribution (min/mean/p50/p95/max)
  4. Duplicate analysis (exact + near-dupe rate)
  5. Bottleneck ranking (slowest / largest / most-elements)

Run:
    python analyze_docx_pipeline.py [--dir dummy_data/DOCX]
"""
from __future__ import annotations
import argparse
import statistics
import time
from collections import Counter
from pathlib import Path

from langchain_community.document_loaders import UnstructuredWordDocumentLoader


def _load_raw(path: Path) -> tuple[list, float]:
    """Raw element-mode load, matching the test-runner style."""
    loader = UnstructuredWordDocumentLoader(
        str(path), mode="elements", strategy="fast", languages=["eng"],
    )
    t0 = time.perf_counter()
    docs = loader.load()
    return docs, time.perf_counter() - t0


def _load_production(path: Path) -> tuple[list, float]:
    """Match production kwargs (chunking_strategy=by_title) so we can compare
    raw vs production chunk counts."""
    loader = UnstructuredWordDocumentLoader(
        str(path), mode="elements", strategy="fast",
        chunking_strategy="by_title",
        max_characters=1200, combine_text_under_n_chars=300,
        languages=["eng"],
    )
    t0 = time.perf_counter()
    docs = loader.load()
    return docs, time.perf_counter() - t0


def analyze(docx_dir: Path) -> None:
    files = sorted(docx_dir.glob("*.docx"))
    if not files:
        print(f"No .docx files under {docx_dir}")
        return

    print(f"Analyzing {len(files)} DOCX files in {docx_dir}\n")
    print(f"{'FILE':<50} {'RAW_EL':>7} {'PROD_CHK':>9} "
          f"{'CHARS':>8} {'RAW_S':>7} {'PROD_S':>7}")
    print("-" * 92)

    per_file_stats = []
    all_raw_elements = []
    all_prod_chunks = []

    for p in files:
        try:
            raw_docs, raw_t = _load_raw(p)
            prod_docs, prod_t = _load_production(p)
        except Exception as e:
            print(f"{p.name:<50} FAILED: {type(e).__name__}: {str(e)[:40]}")
            continue

        chars = sum(len(d.page_content) for d in raw_docs)
        categories = Counter(d.metadata.get("category", "Unknown") for d in raw_docs)

        per_file_stats.append({
            "name": p.name, "raw_elems": len(raw_docs),
            "prod_chunks": len(prod_docs), "chars": chars,
            "raw_t": raw_t, "prod_t": prod_t, "categories": categories,
        })
        all_raw_elements.extend(raw_docs)
        all_prod_chunks.extend(prod_docs)

        print(f"{p.name[:50]:<50} {len(raw_docs):>7} {len(prod_docs):>9} "
              f"{chars:>8} {raw_t:>7.2f} {prod_t:>7.2f}")

    # ── Corpus-wide element type histogram ─────────────────────────────────
    print(f"\n{'='*92}\nCORPUS-WIDE ELEMENT-TYPE HISTOGRAM (raw partitioner output)\n{'='*92}")
    corpus_cats = Counter()
    for d in all_raw_elements:
        corpus_cats[d.metadata.get("category", "Unknown")] += 1
    total_raw = sum(corpus_cats.values())
    for cat, n in corpus_cats.most_common():
        share = n / total_raw * 100 if total_raw else 0
        bar = "█" * int(share / 2)
        print(f"  {cat:<25} {n:>6}  ({share:5.1f}%) {bar}")
    print(f"  {'TOTAL':<25} {total_raw:>6}")

    # ── Chunk-size distribution (production chunks) ────────────────────────
    print(f"\n{'='*92}\nPRODUCTION CHUNK-SIZE DISTRIBUTION (by_title chunking)\n{'='*92}")
    sizes = sorted(len(d.page_content) for d in all_prod_chunks)
    if sizes:
        p50 = sizes[len(sizes)//2]
        p95 = sizes[max(0, int(len(sizes)*0.95)-1)]
        p99 = sizes[max(0, int(len(sizes)*0.99)-1)]
        print(f"  n_chunks   : {len(sizes)}")
        print(f"  min chars  : {min(sizes)}")
        print(f"  mean chars : {statistics.mean(sizes):.1f}")
        print(f"  p50 chars  : {p50}")
        print(f"  p95 chars  : {p95}")
        print(f"  p99 chars  : {p99}")
        print(f"  max chars  : {max(sizes)}")

    # ── Duplicate analysis ────────────────────────────────────────────────
    print(f"\n{'='*92}\nDUPLICATE ANALYSIS\n{'='*92}")
    raw_texts = [d.page_content for d in all_raw_elements]
    prod_texts = [d.page_content for d in all_prod_chunks]
    raw_dup = len(raw_texts) - len(set(raw_texts))
    prod_dup = len(prod_texts) - len(set(prod_texts))
    print(f"  Raw elements    : {len(raw_texts)} total, {raw_dup} exact-dup "
          f"({raw_dup/len(raw_texts)*100:.2f}%)")
    print(f"  Production chunks: {len(prod_texts)} total, {prod_dup} exact-dup "
          f"({prod_dup/len(prod_texts)*100:.2f}%)")
    # Normalised near-dup rate (lowercase, whitespace-collapsed)
    import re
    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())
    norm_set = {_norm(t) for t in raw_texts if t.strip()}
    near_dup = len([t for t in raw_texts if t.strip()]) - len(norm_set)
    print(f"  Normalised near-dup (raw): {near_dup} "
          f"({near_dup/max(1,len(raw_texts))*100:.2f}%)")

    # ── Bottleneck ranking ────────────────────────────────────────────────
    print(f"\n{'='*92}\nBOTTLENECK RANKING\n{'='*92}")
    if per_file_stats:
        slowest = sorted(per_file_stats, key=lambda s: s["raw_t"], reverse=True)[:3]
        print("  Slowest to parse (raw partitioner):")
        for s in slowest:
            print(f"    {s['raw_t']:6.2f}s  {s['name']}")
        largest = sorted(per_file_stats, key=lambda s: s["chars"], reverse=True)[:3]
        print("  Largest by char count:")
        for s in largest:
            print(f"    {s['chars']:>7} chars  {s['name']}")
        most_elems = sorted(per_file_stats, key=lambda s: s["raw_elems"], reverse=True)[:3]
        print("  Most elements:")
        for s in most_elems:
            print(f"    {s['raw_elems']:>4} elems   {s['name']}")

    # ── Chunk-reduction ratio (raw vs production) ─────────────────────────
    print(f"\n{'='*92}\nCHUNK REDUCTION (raw → production, via by_title chunking)\n{'='*92}")
    total_raw_el = sum(s["raw_elems"] for s in per_file_stats)
    total_prod_ch = sum(s["prod_chunks"] for s in per_file_stats)
    if total_raw_el:
        ratio = total_prod_ch / total_raw_el
        print(f"  Total raw elements : {total_raw_el}")
        print(f"  Total prod chunks  : {total_prod_ch}")
        print(f"  Reduction factor   : {ratio:.2%} "
              f"({1-ratio:.1%} of elements merged/grouped)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("dummy_data/DOCX"))
    args = ap.parse_args()
    analyze(args.dir.resolve())
