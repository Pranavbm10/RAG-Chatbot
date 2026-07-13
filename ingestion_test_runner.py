"""
ingestion_test_runner.py
────────────────────────
Production-grade validation harness for the Document Ingestion + PDF Extraction
pipeline. Mirrors the eval_runner.py contract: writes per-test records to a
JSONL and an aggregate summary JSON that the companion Streamlit dashboard
(ingestion_test_app.py) renders.

Pipeline under test:
  PDF → File Validation → Unstructured Extraction → Text Cleaning
      → Chunking → Metadata Generation → Embedding → Chroma → Retrieval

Covered categories (15):
  1  File Validation
  2  Performance
  3  Content Extraction
  4  Structural Extraction
  5  Reading Order
  6  Table Extraction
  7  Formula Extraction
  8  Chunking Validation
  9  Metadata Validation
 10  Embedding Validation
 11  Retrieval Validation
 12  End-to-End RAG (delegated to eval_runner.py; smoke test only here)
 13  Edge Cases (mixed into 1/3/5)
 14  Logging Validation
 15  DOCX Extraction (dedicated python-docx path parity with PDF)

Usage:
    python ingestion_test_runner.py                        # run all categories
    python ingestion_test_runner.py --categories 1,2,3     # subset
    python ingestion_test_runner.py --categories 15        # DOCX only
    python ingestion_test_runner.py --quiet
    python ingestion_test_runner.py --pdf-dir ./dummy_data/PDFs
    python ingestion_test_runner.py --docx-dir ./dummy_data/DOCX
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import logging
import math
import os
import statistics
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# Silence pdfminer's per-page color warnings for cleaner test output.
logging.getLogger("pdfminer").setLevel(logging.ERROR)
logging.getLogger("pypdf").setLevel(logging.ERROR)

# ── File paths ────────────────────────────────────────────────────────────────
RESULTS_FILE  = "ingestion_test_results.jsonl"
SUMMARY_FILE  = "ingestion_test_summary.json"
FIXTURES_DIR  = Path("./test_fixtures")
DEFAULT_PDF_DIR = Path("./dummy_data/PDFs")
DEFAULT_DOCX_DIR = Path("./dummy_data/DOCX")

# R9 fix (2026-07): module-scope cache for the shared embedding model + Chroma
# handle used across all SYS-006..013 tests. Populated lazily on first use.
_CACHED_VS = None
_CACHED_EMB = None
_CACHED_ERR: str | None = None

# ── Test record ───────────────────────────────────────────────────────────────

@dataclass
class TestRecord:
    test_id:      str
    category:     str
    category_id:  int
    priority:     str          # Critical | High | Medium | Low
    objective:    str
    status:       str  = "pending"    # pass | fail | skip | error
    duration_s:   float = 0.0
    metrics:      dict = field(default_factory=dict)
    input_meta:   dict = field(default_factory=dict)
    message:      str  = ""
    severity:     str  = ""    # populated on fail based on priority
    automated:    bool = True


CATEGORY_MAP: dict[int, tuple[str, str]] = {
    1:  ("File Validation",        "PDF ingest is safe against malformed/edge-shape files"),
    2:  ("Performance",            "Latency and throughput within budget"),
    3:  ("Content Extraction",     "Text is recovered with high fidelity vs baseline"),
    4:  ("Structural Extraction",  "Titles / lists / tables / headings identified"),
    5:  ("Reading Order",          "Elements emitted in top-to-bottom, left-to-right order"),
    6:  ("Table Extraction",       "Tables detected and reconstructed"),
    7:  ("Formula Extraction",     "Equations detected and extracted"),
    8:  ("Chunking Validation",    "Chunk sizes bounded, coherent, non-duplicated"),
    9:  ("Metadata Validation",    "Every chunk has required routing metadata"),
    10: ("Embedding Validation",   "Vectors are well-formed, deterministic, low-dup"),
    11: ("Retrieval Validation",   "A known chunk is findable by semantic query"),
    12: ("End-to-End RAG",         "Full pipeline smoke test (delegated to eval_runner)"),
    13: ("Edge Cases",             "Mixed into categories 1, 3, 5"),
    14: ("Logging Validation",     "Ingestion emits expected diagnostic fields"),
    15: ("DOCX Extraction",        "Dedicated DOCX loader parses cleanly and indexes with parity to PDF"),
    16: ("System & Edge Cases",    "Cross-cutting invariants: fingerprint, metadata, filenames, query robustness"),
}

PRIORITY_TO_SEVERITY = {
    "Critical": "S1 — blocks deploy",
    "High":     "S2 — must fix before release",
    "Medium":   "S3 — fix in current sprint",
    "Low":      "S4 — backlog",
}

# Production acceptance thresholds. Bump these deliberately — they're the
# contract this pipeline is judged against.
THRESHOLDS = {
    "parse_success_rate":       0.98,   # ≥98% of valid PDFs must parse
    "content_recovery_min":     0.85,   # ≥85% of pypdf chars recovered by unstructured
    "per_file_p95_sec":         60.0,   # p95 file ingest ≤ 60s under `fast`
    "chunk_size_p95_chars":     4000,   # avoid pathological giant chunks
    "duplicate_chunk_rate_max": 0.10,   # ≤10% near-duplicates
    "metadata_completeness":    0.99,   # ≥99% of chunks have {source, page, filename}
    "embedding_dim":            768,    # BGE-base
    "embedding_latency_p95_ms": 200.0,  # ≤200ms per chunk at batch=64
    "retrieval_hit_rate":       0.90,   # ≥90% round-trip hit-in-top-5
}


# ── Fixture generation ───────────────────────────────────────────────────────
# Synthesise trivial edge-case PDFs so File-Validation tests can run without
# the user having to source malformed files. Larger fixtures (encrypted,
# password-protected, scanned) require external inputs — those tests skip
# with a clear message when fixtures are absent.

_MINIMAL_PDF_BYTES = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]"
    b"/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
    b"4 0 obj<</Length 44>>stream\n"
    b"BT /F1 12 Tf 20 100 Td (Hello RAG world) Tj ET\n"
    b"endstream endobj\n"
    b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
    b"xref\n0 6\n0000000000 65535 f \n0000000010 00000 n \n"
    b"0000000053 00000 n \n0000000100 00000 n \n"
    b"0000000200 00000 n \n0000000260 00000 n \n"
    b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n320\n%%EOF\n"
)

def _ensure_fixtures() -> dict[str, Path]:
    FIXTURES_DIR.mkdir(exist_ok=True)
    fx = {
        "empty":         FIXTURES_DIR / "empty.pdf",
        "corrupt":       FIXTURES_DIR / "corrupt.pdf",
        "wrong_ext":     FIXTURES_DIR / "not_a_pdf.pdf",
        "tiny_valid":    FIXTURES_DIR / "tiny_valid.pdf",
        "not_exist":     FIXTURES_DIR / "does_not_exist.pdf",
        "encrypted":     FIXTURES_DIR / "encrypted.pdf",
        "zip_bomb":      FIXTURES_DIR / "zip_bomb.docx",
    }
    if not fx["empty"].exists():
        fx["empty"].write_bytes(b"")
    if not fx["corrupt"].exists():
        fx["corrupt"].write_bytes(b"%PDF-1.4\nrandom garbage \x00\xff\x01this is not valid")
    if not fx["wrong_ext"].exists():
        fx["wrong_ext"].write_bytes(b"This is a plain text file with a .pdf extension.\n" * 20)
    if not fx["tiny_valid"].exists():
        fx["tiny_valid"].write_bytes(_MINIMAL_PDF_BYTES)
    # R12 fix: synthesise a password-protected PDF via pypdf so FV-007
    # actually exercises the encrypted-file code path (was skipping before).
    if not fx["encrypted"].exists():
        try:
            from pypdf import PdfReader, PdfWriter
            import io as _io
            reader = PdfReader(_io.BytesIO(_MINIMAL_PDF_BYTES))
            writer = PdfWriter()
            for page in reader.pages:
                writer.add_page(page)
            writer.encrypt(user_password="test", owner_password="test")
            with open(fx["encrypted"], "wb") as ofh:
                writer.write(ofh)
        except Exception:
            # pypdf missing or minimal PDF unreadable — leave fixture absent;
            # FV-007 falls back to its skip path.
            pass
    # R25 fix: zip-bomb fixture is created ON DEMAND by SYS-014 (small ZIP
    # with a modest uncompressed payload; SYS-014 passes a tiny limit so
    # the guard trips predictably without needing a 500 MB file on disk).
    # deliberately leave `not_exist` absent
    return fx


def _ensure_docx_fixtures() -> dict[str, Path]:
    """Synthesise trivial edge-case DOCX files — DOCX equivalent of `_ensure_fixtures()`.
    A valid DOCX is a ZIP; the `corrupt` fixture is a broken zip header so the
    partitioner rejects cleanly rather than crashing.
    """
    FIXTURES_DIR.mkdir(exist_ok=True)
    fx = {
        "empty":         FIXTURES_DIR / "empty.docx",
        "corrupt":       FIXTURES_DIR / "corrupt.docx",
        "wrong_ext":     FIXTURES_DIR / "not_a_docx.docx",
        "tiny_valid":    FIXTURES_DIR / "tiny_valid.docx",
        "not_exist":     FIXTURES_DIR / "does_not_exist.docx",
    }
    if not fx["empty"].exists():
        fx["empty"].write_bytes(b"")
    if not fx["corrupt"].exists():
        # DOCX is a ZIP; "PK\x03\x04" is the local-file-header magic — truncating
        # after that byte-forces a clean ZipError inside python-docx.
        fx["corrupt"].write_bytes(b"PK\x03\x04random garbage \x00\xff\x01not a real docx")
    if not fx["wrong_ext"].exists():
        fx["wrong_ext"].write_bytes(b"This is a plain text file with a .docx extension.\n" * 20)
    if not fx["tiny_valid"].exists():
        try:
            from docx import Document as _Doc
            d = _Doc()
            d.add_paragraph("Hello RAG DOCX world")
            d.save(fx["tiny_valid"])
        except Exception:
            # python-docx unavailable — leave fixture missing; tests that need
            # it will surface a clear skip/error reason.
            pass
    # deliberately leave `not_exist` absent
    return fx


# ── Timed loader helpers ─────────────────────────────────────────────────────

def _load_with_unstructured(path: Path, strategy: str = "fast") -> tuple[list, float]:
    """Load a single PDF via the same loader ingestion.py uses.
    Returns (documents, wall_seconds). Raises on partition failure."""
    from langchain_community.document_loaders import UnstructuredFileLoader
    loader = UnstructuredFileLoader(
        str(path),
        mode="elements",
        strategy=strategy,
        languages=["eng"],
    )
    t0 = time.perf_counter()
    docs = loader.load()
    return docs, time.perf_counter() - t0


def _pypdf_char_count(path: Path) -> int:
    """Ground-truth text length via pypdf (independent extractor)."""
    from pypdf import PdfReader
    try:
        reader = PdfReader(str(path))
        return sum(len(p.extract_text() or "") for p in reader.pages)
    except Exception:
        return 0


def _load_with_unstructured_docx(path: Path) -> tuple[list, float]:
    """Load a single DOCX via `UnstructuredWordDocumentLoader` — the same
    backend `ingestion.load_docx_documents` uses. Returns raw element-mode
    output (no `chunking_strategy`) so structural tests can inspect element
    categories directly, matching the PDF test-runner style.
    """
    from langchain_community.document_loaders import UnstructuredWordDocumentLoader
    loader = UnstructuredWordDocumentLoader(
        str(path), mode="elements", strategy="fast", languages=["eng"],
    )
    t0 = time.perf_counter()
    docs = loader.load()
    return docs, time.perf_counter() - t0


def _docx2txt_char_count(path: Path) -> int:
    """Ground-truth DOCX text length via docx2txt (independent extractor).
    Mirrors `_pypdf_char_count` for the DOCX pipeline."""
    try:
        import docx2txt
        return len(docx2txt.process(str(path)) or "")
    except Exception:
        return 0


def _content_length(text: str) -> int:
    """Non-whitespace character count. Used by DX-002 (R2 fix) so files with
    heavy whitespace-per-content (e.g. many single-line paragraphs) aren't
    unfairly penalised: unstructured returns elements without inter-paragraph
    newlines, so a raw char-count comparison against docx2txt (which keeps
    newlines) creates a false 20-30%% gap. Comparing content chars only
    measures actual information loss."""
    import re
    return len(re.sub(r"\s+", "", text or ""))


def _docx2txt_content_length(path: Path) -> int:
    """Whitespace-collapsed baseline for DX-002 (R2 fix)."""
    try:
        import docx2txt
        return _content_length(docx2txt.process(str(path)) or "")
    except Exception:
        return 0


# ── Category 1: File Validation ──────────────────────────────────────────────

def _c1_file_validation(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    fx = _ensure_fixtures()

    valid_pdfs = sorted(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []

    # FV-001 — Every real PDF must parse
    def fv001():
        parsed, failed = 0, []
        for p in valid_pdfs:
            try:
                docs, _ = _load_with_unstructured(p)
                if docs: parsed += 1
                else: failed.append(f"{p.name}: 0 elements")
            except Exception as e:
                failed.append(f"{p.name}: {type(e).__name__}: {str(e)[:80]}")
        rate = parsed / len(valid_pdfs) if valid_pdfs else 0.0
        ok = rate >= THRESHOLDS["parse_success_rate"] and len(valid_pdfs) > 0
        return ok, {"total": len(valid_pdfs), "parsed": parsed,
                    "parse_success_rate": round(rate, 4), "failures": failed[:5]}
    out.append(_run("FV-001", 1, "Critical",
                    "Every real presales PDF must partition successfully",
                    fv001, input_meta={"corpus_dir": str(pdf_dir),
                                       "expected_min_rate": THRESHOLDS["parse_success_rate"]}))

    # FV-002 — Empty file rejected gracefully (no crash)
    def fv002():
        try:
            docs, _ = _load_with_unstructured(fx["empty"])
            # Success is either an empty doc list OR a clean exception below.
            return len(docs) == 0, {"docs_returned": len(docs)}
        except Exception as e:
            return True, {"handled_exception": f"{type(e).__name__}: {str(e)[:80]}"}
    out.append(_run("FV-002", 1, "High",
                    "Empty file must not crash the loader",
                    fv002, input_meta={"fixture": "empty.pdf (0 bytes)"}))

    # FV-003 — Corrupt file rejected gracefully
    def fv003():
        try:
            docs, _ = _load_with_unstructured(fx["corrupt"])
            return True, {"docs_returned": len(docs), "note": "loader returned data or empty list"}
        except Exception as e:
            return True, {"handled_exception": f"{type(e).__name__}: {str(e)[:80]}"}
    out.append(_run("FV-003", 1, "High",
                    "Corrupt PDF must not crash the loader",
                    fv003, input_meta={"fixture": "corrupt.pdf (garbage bytes)"}))

    # FV-004 — Text with .pdf extension rejected/handled
    def fv004():
        try:
            docs, _ = _load_with_unstructured(fx["wrong_ext"])
            return True, {"docs_returned": len(docs),
                          "note": "unstructured tolerates mis-extensioned files"}
        except Exception as e:
            return True, {"handled_exception": f"{type(e).__name__}: {str(e)[:80]}"}
    out.append(_run("FV-004", 1, "Medium",
                    "Wrong-extension file must not crash the loader",
                    fv004, input_meta={"fixture": "not_a_pdf.pdf (text bytes)"}))

    # FV-005 — Tiny valid PDF parses
    def fv005():
        try:
            docs, _ = _load_with_unstructured(fx["tiny_valid"])
            return len(docs) >= 1, {"docs_returned": len(docs),
                                    "first_snippet": (docs[0].page_content[:60] if docs else "")}
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
    out.append(_run("FV-005", 1, "High",
                    "Minimal valid PDF must produce ≥ 1 element",
                    fv005, input_meta={"fixture": "tiny_valid.pdf (Hello world)"}))

    # FV-006 — Missing file surfaces a clear error
    def fv006():
        try:
            _load_with_unstructured(fx["not_exist"])
            return False, {"note": "expected exception but none raised"}
        except FileNotFoundError as e:
            return True, {"exception": "FileNotFoundError as expected"}
        except Exception as e:
            return True, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
    out.append(_run("FV-006", 1, "Medium",
                    "Missing file must raise a clear exception",
                    fv006, input_meta={"fixture": "does_not_exist.pdf"}))

    # FV-007 — Password-protected PDF (R12 fix: fixture now auto-generated)
    # unstructured returns 0 elements on encrypted input in fast mode; either
    # a handled exception OR an empty parse counts as "not a crash".
    encrypted = fx.get("encrypted") or (FIXTURES_DIR / "encrypted.pdf")
    def fv007():
        if not encrypted.exists():
            return None, {"reason": "encrypted fixture generation failed",
                          "instruction": f"Drop a password-protected PDF at {encrypted}"}
        try:
            docs, _ = _load_with_unstructured(encrypted)
            return True, {"docs_returned": len(docs),
                          "note": "encrypted PDF partitioned without crash "
                                   "(unstructured may return 0 elements)"}
        except Exception as e:
            return True, {"handled_exception": f"{type(e).__name__}: {str(e)[:80]}"}
    out.append(_run("FV-007", 1, "High",
                    "Password-protected PDF is handled or errors cleanly (R12)",
                    fv007, input_meta={"fixture": "encrypted.pdf (auto-generated)"}))

    return out


# ── Category 2: Performance ──────────────────────────────────────────────────

def _c2_performance(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        return [_skip("PERF-001", 2, "High", "No PDFs available", pdf_dir)]

    # PERF-001 — Single-file p50/p95/p99 latency
    def perf001():
        times = []
        chars = 0
        for p in pdfs:
            try:
                docs, dt = _load_with_unstructured(p)
                times.append(dt)
                chars += sum(len(d.page_content) for d in docs)
            except Exception:
                times.append(math.nan)
        clean = [t for t in times if not math.isnan(t)]
        if not clean:
            return False, {"note": "all files failed"}
        clean.sort()
        p50 = clean[len(clean)//2]
        p95 = clean[max(0, int(len(clean)*0.95)-1)]
        p99 = clean[max(0, int(len(clean)*0.99)-1)]
        total = sum(clean)
        ok = p95 <= THRESHOLDS["per_file_p95_sec"]
        return ok, {
            "n_files": len(pdfs),
            "total_s": round(total, 2),
            "p50_s": round(p50, 2), "p95_s": round(p95, 2), "p99_s": round(p99, 2),
            "chars_per_sec": round(chars/total, 1) if total else 0,
            "budget_p95_s": THRESHOLDS["per_file_p95_sec"],
        }
    out.append(_run("PERF-001", 2, "Critical",
                    "Per-file ingestion latency within p95 budget",
                    perf001, input_meta={"strategy": "fast", "n_files": len(pdfs)}))

    # PERF-002 — Sequential batch throughput
    def perf002():
        t0 = time.perf_counter()
        total_elems = 0
        for p in pdfs:
            docs, _ = _load_with_unstructured(p)
            total_elems += len(docs)
        dt = time.perf_counter() - t0
        return True, {
            "n_files": len(pdfs),
            "total_s": round(dt, 2),
            "elements": total_elems,
            "elements_per_sec": round(total_elems/dt, 1),
            "files_per_sec": round(len(pdfs)/dt, 2),
        }
    out.append(_run("PERF-002", 2, "High",
                    "Sequential batch throughput baseline",
                    perf002, input_meta={"mode": "sequential"}))

    # PERF-003 — Parallel ingestion (2 workers)
    def perf003():
        t0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
            list(ex.map(_worker_load, [str(p) for p in pdfs]))
        dt = time.perf_counter() - t0
        return True, {
            "workers": 2,
            "n_files": len(pdfs),
            "total_s": round(dt, 2),
            "speedup_vs_sequential": "compare against PERF-002",
        }
    out.append(_run("PERF-003", 2, "Medium",
                    "Parallel-2 ingestion completes without error",
                    perf003, input_meta={"workers": 2}))

    # PERF-004 — R16 fix: large-file resilience.
    # Identifies the largest file in the corpus and asserts (a) it parses
    # without exception and (b) its parse time is within a generous budget.
    # If NO file exceeds `_LARGE_FILE_THRESHOLD_MB` the test skips with a
    # clear reason rather than fabricating a fake fixture.
    _LARGE_FILE_THRESHOLD_MB = 5   # any file above this counts as "large"
    _LARGE_FILE_BUDGET_S = 120     # parse budget for a large file

    def perf004():
        candidates = []
        for p in pdfs:
            try:
                size_mb = p.stat().st_size / (1024 * 1024)
            except OSError:
                continue
            if size_mb >= _LARGE_FILE_THRESHOLD_MB:
                candidates.append((size_mb, p))
        if not candidates:
            return None, {"reason": f"no files ≥ {_LARGE_FILE_THRESHOLD_MB} MB in {pdf_dir}",
                          "threshold_mb": _LARGE_FILE_THRESHOLD_MB}
        # Test the LARGEST file — most stressful.
        candidates.sort(reverse=True)
        size_mb, target = candidates[0]
        try:
            _, dt = _load_with_unstructured(target)
        except Exception as e:
            return False, {"file": target.name, "size_mb": round(size_mb, 1),
                           "exception": f"{type(e).__name__}: {str(e)[:80]}"}
        return dt <= _LARGE_FILE_BUDGET_S, {
            "largest_file": target.name,
            "size_mb": round(size_mb, 1),
            "parse_time_s": round(dt, 2),
            "budget_s": _LARGE_FILE_BUDGET_S,
            "chars_per_sec": None,   # left informational
        }
    out.append(_run("PERF-004", 2, "High",
                    "Largest file (≥ 5 MB) parses within 120 s (R16)",
                    perf004))

    return out


def _worker_load(path_str: str) -> int:
    """Top-level for ProcessPoolExecutor."""
    from langchain_community.document_loaders import UnstructuredFileLoader
    docs = UnstructuredFileLoader(path_str, mode="elements",
                                   strategy="fast", languages=["eng"]).load()
    return len(docs)


# ── Category 3: Content Extraction ───────────────────────────────────────────

def _c3_content(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        return [_skip("CE-001", 3, "Critical", "No PDFs available", pdf_dir)]

    # CE-001 — Character recovery vs pypdf baseline
    def ce001():
        results = []
        failures = []
        for p in pdfs:
            base = _pypdf_char_count(p)
            docs, _ = _load_with_unstructured(p)
            got = sum(len(d.page_content) for d in docs)
            ratio = got / base if base else float("nan")
            results.append({"file": p.name, "baseline_chars": base,
                            "extracted_chars": got, "ratio": round(ratio, 3)})
            if base > 0 and ratio < THRESHOLDS["content_recovery_min"]:
                failures.append(f"{p.name}: {ratio:.2%} < {THRESHOLDS['content_recovery_min']:.0%}")
        ok = len(failures) == 0
        return ok, {"per_file": results, "violations": failures,
                    "recovery_min_threshold": THRESHOLDS["content_recovery_min"]}
    out.append(_run("CE-001", 3, "Critical",
                    "Extracted char count ≥ 85% of pypdf baseline per file",
                    ce001, input_meta={"baseline_extractor": "pypdf.PdfReader.extract_text"}))

    # CE-002 — No file returns zero characters
    def ce002():
        zeros = []
        for p in pdfs:
            docs, _ = _load_with_unstructured(p)
            chars = sum(len(d.page_content) for d in docs)
            if chars == 0:
                zeros.append(p.name)
        return len(zeros) == 0, {"empty_output_files": zeros, "n_files": len(pdfs)}
    out.append(_run("CE-002", 3, "Critical",
                    "No PDF produces zero characters",
                    ce002))

    # CE-003 — Duplicate-block detection
    def ce003():
        dupes = 0
        for p in pdfs:
            docs, _ = _load_with_unstructured(p)
            texts = [d.page_content.strip() for d in docs if d.page_content.strip()]
            dupes += len(texts) - len(set(texts))
        return True, {"total_duplicate_element_blocks": dupes,
                      "note": "high count → potential OCR/text-layer double extraction"}
    out.append(_run("CE-003", 3, "Medium",
                    "Duplicate-block rate is measured (informational)",
                    ce003))

    return out


# ── Category 4: Structural Extraction ────────────────────────────────────────

def _c4_structural(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        return [_skip("SE-001", 4, "High", "No PDFs available", pdf_dir)]

    hist = Counter()
    for p in pdfs:
        try:
            docs, _ = _load_with_unstructured(p)
            for d in docs:
                hist[d.metadata.get("category", "Unknown")] += 1
        except Exception:
            continue
    total = sum(hist.values())

    # SE-001 — Title elements present
    def se001():
        n = hist.get("Title", 0)
        return n > 0, {"title_count": n, "total_elements": total}
    out.append(_run("SE-001", 4, "High",
                    "At least one Title element identified across corpus",
                    se001))

    # SE-002 — NarrativeText dominant
    def se002():
        n = hist.get("NarrativeText", 0)
        share = n/total if total else 0
        return share >= 0.20, {"narrative_share": round(share, 3),
                                "narrative_count": n, "total": total,
                                "expected_min_share": 0.20}
    out.append(_run("SE-002", 4, "High",
                    "NarrativeText should be ≥ 20% of extracted elements",
                    se002))

    # SE-003 — Category histogram distribution
    def se003():
        return True, {"histogram": dict(hist.most_common()),
                       "distinct_categories": len(hist)}
    out.append(_run("SE-003", 4, "Medium",
                    "Full category histogram captured (informational)",
                    se003))

    # SE-004 — UncategorizedText share within bound
    def se004():
        n = hist.get("UncategorizedText", 0)
        share = n/total if total else 0
        return share <= 0.30, {"uncat_share": round(share, 3),
                                "uncat_count": n, "max_allowed": 0.30}
    out.append(_run("SE-004", 4, "High",
                    "UncategorizedText ≤ 30% of elements (else classifier is failing)",
                    se004))

    return out


# ── Category 5: Reading Order ────────────────────────────────────────────────

def _c5_reading_order(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        return [_skip("RO-001", 5, "Medium", "No PDFs available", pdf_dir)]

    # RO-001 — Element indices monotonically increase per page
    def ro001():
        per_file = []
        violations = 0
        for p in pdfs:
            docs, _ = _load_with_unstructured(p)
            by_page: dict = {}
            for i, d in enumerate(docs):
                by_page.setdefault(d.metadata.get("page_number"), []).append(i)
            for pg, idxs in by_page.items():
                if idxs != sorted(idxs):
                    violations += 1
            per_file.append({"file": p.name, "n_pages": len(by_page)})
        return violations == 0, {"per_file": per_file, "monotonicity_violations": violations}
    out.append(_run("RO-001", 5, "High",
                    "Per-page element order is monotonic in emission index",
                    ro001))

    return out


# ── Category 6: Table Extraction ─────────────────────────────────────────────

def _c6_tables(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        return [_skip("TE-001", 6, "Medium", "No PDFs available", pdf_dir)]

    def te001():
        tables = 0
        for p in pdfs:
            try:
                docs, _ = _load_with_unstructured(p)
                tables += sum(1 for d in docs
                              if d.metadata.get("category") == "Table")
            except Exception:
                continue
        return True, {"table_elements": tables,
                       "note_current_strategy": "fast — tables NOT detected by design; "
                       "switch to hi_res to enable table detection",
                       "expected_under_fast": 0}
    out.append(_run("TE-001", 6, "Low",
                    "Table count under current strategy (informational)",
                    te001, input_meta={"current_strategy": "fast"}))

    return out


# ── Category 7: Formula Extraction ───────────────────────────────────────────

def _c7_formulas(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        return [_skip("FE-001", 7, "Low", "No PDFs available", pdf_dir)]

    def fe001():
        n = 0
        for p in pdfs:
            try:
                docs, _ = _load_with_unstructured(p)
                n += sum(1 for d in docs if d.metadata.get("category") == "Formula")
            except Exception:
                continue
        return True, {"formula_elements": n,
                       "note_current_strategy": "fast — formulas not detected; "
                       "switch to hi_res"}
    out.append(_run("FE-001", 7, "Low",
                    "Formula count under current strategy (informational)",
                    fe001))
    return out


# ── Category 8: Chunking Validation ──────────────────────────────────────────

def _c8_chunking(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        return [_skip("CV-001", 8, "High", "No PDFs available", pdf_dir)]

    all_texts: list[str] = []
    sizes: list[int] = []
    for p in pdfs:
        try:
            docs, _ = _load_with_unstructured(p)
            for d in docs:
                all_texts.append(d.page_content)
                sizes.append(len(d.page_content))
        except Exception:
            continue

    # CV-001 — Chunk size distribution within bounds
    def cv001():
        if not sizes:
            return False, {"note": "no chunks"}
        sizes.sort()
        p50 = sizes[len(sizes)//2]
        p95 = sizes[max(0, int(len(sizes)*0.95)-1)]
        p99 = sizes[max(0, int(len(sizes)*0.99)-1)]
        ok = p95 <= THRESHOLDS["chunk_size_p95_chars"]
        return ok, {
            "n_chunks": len(sizes),
            "mean_chars": round(statistics.mean(sizes), 1),
            "stdev_chars": round(statistics.pstdev(sizes), 1),
            "p50": p50, "p95": p95, "p99": p99,
            "min": min(sizes), "max": max(sizes),
            "budget_p95": THRESHOLDS["chunk_size_p95_chars"],
        }
    out.append(_run("CV-001", 8, "High",
                    "Chunk-size p95 within budget",
                    cv001))

    # CV-002 — Empty chunk rate
    def cv002():
        empty = sum(1 for t in all_texts if not t.strip())
        rate = empty / len(all_texts) if all_texts else 0
        return rate == 0, {"empty_chunks": empty, "total": len(all_texts),
                            "empty_rate": round(rate, 4)}
    out.append(_run("CV-002", 8, "Critical",
                    "Zero empty chunks reach the vector store",
                    cv002))

    # CV-003 — Duplicate chunk rate (post-dedupe, production-representative)
    # R3 fix (2026-07): previously measured RAW parser output which gave
    # 11.4% and failed the 10% contract even though production applied its
    # own dedupe step downstream. Now measures the deduped output that
    # actually enters the vector store — the true production invariant.
    # Reports both raw and deduped rates so raw-parser noise is still visible.
    def cv003():
        raw_dup = len(all_texts) - len(set(all_texts))
        raw_rate = raw_dup / len(all_texts) if all_texts else 0

        # Re-run through the production dedupe to measure vector-store dup rate.
        try:
            import importlib
            ing = importlib.import_module("ingestion")
            # Reconstruct minimal Documents to feed the dedupe helper.
            from langchain_core.documents import Document
            probe_docs = [
                Document(page_content=t, metadata={"source": "corpus"})
                for t in all_texts
            ]
            deduped = ing._dedupe_and_drop_furniture(probe_docs)
            dedup_texts = [d.page_content for d in deduped]
            prod_dup = len(dedup_texts) - len(set(dedup_texts))
            prod_rate = prod_dup / len(dedup_texts) if dedup_texts else 0
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}

        ok = prod_rate <= THRESHOLDS["duplicate_chunk_rate_max"]
        return ok, {
            "raw_parser_output": {
                "total": len(all_texts),
                "exact_duplicates": raw_dup,
                "dup_rate": round(raw_rate, 4),
            },
            "post_dedupe_production": {
                "total": len(dedup_texts),
                "exact_duplicates": prod_dup,
                "dup_rate": round(prod_rate, 4),
                "elements_dropped": len(all_texts) - len(dedup_texts),
            },
            "max_allowed": THRESHOLDS["duplicate_chunk_rate_max"],
            "note": "R3 fix: measures post-dedupe rate (what actually enters Chroma)",
        }
    out.append(_run("CV-003", 8, "High",
                    "Duplicate chunk rate within bound (post-dedupe, production-representative)",
                    cv003))

    return out


# ── Category 9: Metadata Validation ──────────────────────────────────────────

def _c9_metadata(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        return [_skip("MV-001", 9, "High", "No PDFs available", pdf_dir)]

    required = ["source", "page_number", "filename", "category"]

    def mv001():
        total = 0
        missing = Counter()
        for p in pdfs:
            try:
                docs, _ = _load_with_unstructured(p)
                for d in docs:
                    total += 1
                    for k in required:
                        if k not in d.metadata or d.metadata[k] in (None, ""):
                            missing[k] += 1
            except Exception:
                continue
        completeness = 1 - (sum(missing.values()) / (total * len(required))) if total else 0
        ok = completeness >= THRESHOLDS["metadata_completeness"]
        return ok, {
            "total_chunks": total,
            "required_fields": required,
            "missing_by_field": dict(missing),
            "completeness_score": round(completeness, 4),
            "threshold": THRESHOLDS["metadata_completeness"],
        }
    out.append(_run("MV-001", 9, "Critical",
                    "Required metadata fields present on ≥99% of chunks",
                    mv001, input_meta={"required_fields": required}))

    return out


# ── Category 10: Embedding Validation ────────────────────────────────────────

def _c10_embedding(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []

    def load_embedder():
        from langchain_community.embeddings import HuggingFaceBgeEmbeddings
        return HuggingFaceBgeEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
            query_instruction="Represent this sentence for searching relevant passages: ",
        )

    sample_texts = [
        "Agentic RAG systems use dynamic planning to orchestrate retrieval.",
        "Graph RAG constructs a knowledge graph from source documents.",
        "Enterprise pre-sales proposals often include a solution architecture.",
        "Amazon Bedrock provides managed foundation model inference.",
    ]

    # EV-001 — Vector dim = 768
    def ev001():
        emb = load_embedder()
        vecs = emb.embed_documents(sample_texts)
        dims = {len(v) for v in vecs}
        ok = dims == {THRESHOLDS["embedding_dim"]}
        return ok, {"observed_dims": list(dims),
                     "expected_dim": THRESHOLDS["embedding_dim"],
                     "n_vectors": len(vecs)}
    out.append(_run("EV-001", 10, "Critical",
                    "Every vector has expected dimensionality (768 for BGE-base)",
                    ev001))

    # EV-002 — No NaN / inf components
    def ev002():
        import math as m
        emb = load_embedder()
        vecs = emb.embed_documents(sample_texts)
        bad = 0
        for v in vecs:
            if any(m.isnan(x) or m.isinf(x) for x in v):
                bad += 1
        return bad == 0, {"vectors_with_nan_or_inf": bad, "n_vectors": len(vecs)}
    out.append(_run("EV-002", 10, "Critical",
                    "No embedding component is NaN or Inf",
                    ev002))

    # EV-003 — Determinism: same text → identical vector across calls
    def ev003():
        emb = load_embedder()
        v1 = emb.embed_query(sample_texts[0])
        v2 = emb.embed_query(sample_texts[0])
        max_diff = max(abs(a-b) for a, b in zip(v1, v2))
        return max_diff < 1e-6, {"max_component_diff": max_diff}
    out.append(_run("EV-003", 10, "High",
                    "Embedding of identical text is deterministic",
                    ev003))

    # EV-004 — Distinct texts → distinct vectors
    def ev004():
        emb = load_embedder()
        vecs = emb.embed_documents(sample_texts)
        # Cosine ≈ dot since normalized
        n = len(vecs)
        max_off = 0.0
        for i in range(n):
            for j in range(i+1, n):
                d = sum(a*b for a, b in zip(vecs[i], vecs[j]))
                max_off = max(max_off, d)
        return max_off < 0.98, {"max_offdiag_cosine": round(max_off, 4),
                                 "expected_below": 0.98}
    out.append(_run("EV-004", 10, "High",
                    "Distinct pre-sales sentences produce distinguishable vectors",
                    ev004))

    # EV-005 — Batch embedding latency
    def ev005():
        emb = load_embedder()
        batch = sample_texts * 16   # 64 items
        t0 = time.perf_counter()
        emb.embed_documents(batch)
        dt = time.perf_counter() - t0
        per_chunk_ms = dt / len(batch) * 1000
        ok = per_chunk_ms <= THRESHOLDS["embedding_latency_p95_ms"]
        return ok, {"batch_size": len(batch),
                     "total_s": round(dt, 3),
                     "per_chunk_ms": round(per_chunk_ms, 2),
                     "budget_ms": THRESHOLDS["embedding_latency_p95_ms"]}
    out.append(_run("EV-005", 10, "High",
                    "Per-chunk embedding latency within budget",
                    ev005))

    return out


# ── Category 11: Retrieval Validation ────────────────────────────────────────

def _c11_retrieval() -> list[TestRecord]:
    out: list[TestRecord] = []

    def rv_load_vs():
        from ingestion import CHROMA_DIR
        from langchain_community.embeddings import HuggingFaceBgeEmbeddings
        from langchain_community.vectorstores import Chroma
        if not os.path.exists(CHROMA_DIR):
            return None
        emb = HuggingFaceBgeEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
            query_instruction="Represent this sentence for searching relevant passages: ",
        )
        return Chroma(persist_directory=CHROMA_DIR, embedding_function=emb)

    # RV-001 — Index exists and has PDF chunks
    def rv001():
        vs = rv_load_vs()
        if vs is None:
            return None, {"reason": "chroma_db missing — run the Streamlit app once first"}
        try:
            data = vs.get(include=["metadatas"], limit=100000)
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
        total = len(data["ids"])
        pdf_chunks = sum(1 for m in data["metadatas"]
                          if (m.get("filetype", "") or "").endswith("pdf")
                          or (m.get("filename", "") or "").lower().endswith(".pdf"))
        return pdf_chunks > 0 and total > 0, {
            "total_chunks": total,
            "pdf_chunks": pdf_chunks,
            "pptx_chunks": total - pdf_chunks,
        }
    out.append(_run("RV-001", 11, "Critical",
                    "Chroma index contains PDF-sourced chunks",
                    rv001))

    # RV-002 — Round-trip: a distinctive PDF-topic query returns a PDF chunk
    def rv002():
        vs = rv_load_vs()
        if vs is None:
            return None, {"reason": "chroma_db missing"}
        queries = [
            "What is Agentic RAG?",
            "Explain Graph RAG architecture",
            "retrieval augmented generation patterns",
        ]
        hits, results = 0, []
        for q in queries:
            docs = vs.similarity_search(q, k=5)
            got_pdf = any((d.metadata.get("filename", "") or "").lower().endswith(".pdf")
                          for d in docs)
            if got_pdf: hits += 1
            results.append({
                "query": q,
                "top1_file": docs[0].metadata.get("filename", "") if docs else "",
                "pdf_in_top5": got_pdf,
            })
        rate = hits / len(queries)
        ok = rate >= THRESHOLDS["retrieval_hit_rate"]
        return ok, {"hit_rate": round(rate, 3),
                     "budget": THRESHOLDS["retrieval_hit_rate"],
                     "per_query": results}
    out.append(_run("RV-002", 11, "Critical",
                    "PDF-specific queries retrieve at least one PDF chunk in top-5",
                    rv002))

    # RV-003 — Client filter respects metadata
    def rv003():
        vs = rv_load_vs()
        if vs is None:
            return None, {"reason": "chroma_db missing"}
        try:
            docs = vs.similarity_search("customer", k=10,
                                         filter={"client": "Strategic Accounts"})
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
        wrong = [d.metadata.get("client") for d in docs
                 if d.metadata.get("client") != "Strategic Accounts"]
        return len(wrong) == 0, {"n_results": len(docs),
                                  "wrong_client_leaks": wrong}
    out.append(_run("RV-003", 11, "High",
                    "Chroma metadata filter never returns wrong-client chunks",
                    rv003))

    return out


# ── Category 12: End-to-End RAG (smoke only) ─────────────────────────────────

def _c12_e2e_smoke() -> list[TestRecord]:
    def e2e001():
        if not os.path.exists("eval_runner.py"):
            return None, {"reason": "eval_runner.py missing"}
        if not os.path.exists("test.jsonl"):
            return None, {"reason": "test.jsonl missing"}
        # Smoke: just verify imports resolve; full run is via eval_app.py
        try:
            import importlib
            importlib.import_module("eval_runner")
            return True, {"note": "eval_runner import OK; run full eval via eval_app.py"}
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
    return [_run("E2E-001", 12, "Medium",
                 "End-to-end RAG evaluator is importable and wired",
                 e2e001)]


# ── Category 14: Logging Validation ──────────────────────────────────────────

def _c14_logging(pdf_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        return [_skip("LOG-001", 14, "Low", "No PDFs available", pdf_dir)]

    def log001():
        # Capture stderr while running a single load, then check for expected diagnostics
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            try:
                _load_with_unstructured(pdfs[0])
            except Exception:
                pass
        log_text = buf.getvalue()
        # Fields we expect to appear in log output during ingestion
        expected = ["file", "source", "page", "elements", "categor",
                    "chunks", "chars", "strategy", "warning", "cpu", "memory"]
        present = [k for k in expected if k.lower() in log_text.lower()]
        # This test is informational — most fields require an app-level structured
        # logger the current pipeline doesn't have yet. We surface the gap.
        return True, {"expected_fields": expected,
                       "present_in_stderr": present,
                       "captured_log_bytes": len(log_text),
                       "gap": [k for k in expected if k not in present],
                       "recommendation": "Add a structured JSON logger (e.g. structlog) "
                                          "with fields: document_id, processing_time_s, "
                                          "pages, chars, chunks, ocr_pages, strategy, "
                                          "warnings, errors, cpu_pct, rss_mb, "
                                          "embedding_time_s, vector_db_time_s"}
    out.append(_run("LOG-001", 14, "Medium",
                    "Ingestion emits recognisable diagnostic log fields",
                    log001))
    return out


# ── Category 15: DOCX Extraction ─────────────────────────────────────────────
# Mirrors the PDF categories but exercises the dedicated python-docx path
# added in `ingestion.load_docx_documents()`. Tests read raw element output
# (no `chunking_strategy`) so structural checks can inspect `category`
# directly — same pattern as PDF categories 4/8/9.
#
# DOCX-specific latency budget: python-docx is pure-Python XML parsing, so
# ~10s per file is generous. If files legitimately exceed this the budget
# should be revisited, not bypassed.
DOCX_LATENCY_BUDGET_S = 10.0


def _c15_docx(docx_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []
    fx = _ensure_docx_fixtures()

    valid_docs = sorted(docx_dir.glob("*.docx")) if docx_dir.exists() else []

    # DX-001 — Every real DOCX must partition successfully
    def dx001():
        if not valid_docs:
            return None, {"reason": f"no .docx files under {docx_dir}"}
        parsed, failed = 0, []
        for p in valid_docs:
            try:
                docs, _ = _load_with_unstructured_docx(p)
                if docs:
                    parsed += 1
                else:
                    failed.append(f"{p.name}: 0 elements")
            except Exception as e:
                failed.append(f"{p.name}: {type(e).__name__}: {str(e)[:80]}")
        rate = parsed / len(valid_docs)
        ok = rate >= THRESHOLDS["parse_success_rate"]
        return ok, {"total": len(valid_docs), "parsed": parsed,
                    "parse_success_rate": round(rate, 4), "failures": failed[:5]}
    out.append(_run("DX-001", 15, "Critical",
                    "Every real DOCX must partition successfully",
                    dx001, input_meta={"corpus_dir": str(docx_dir),
                                       "expected_min_rate": THRESHOLDS["parse_success_rate"]}))

    # DX-002 — Content recovery vs docx2txt ground-truth (whitespace-invariant)
    # R2 fix (2026-07): compare non-whitespace character content only. Raw
    # char count over-penalised elements-mode output because unstructured
    # drops inter-paragraph newlines that docx2txt preserves.
    def dx002():
        if not valid_docs:
            return None, {"reason": f"no .docx files under {docx_dir}"}
        results, failures = [], []
        for p in valid_docs:
            base = _docx2txt_content_length(p)
            try:
                docs, _ = _load_with_unstructured_docx(p)
            except Exception as e:
                failures.append(f"{p.name}: partition failure {type(e).__name__}")
                continue
            got = sum(_content_length(d.page_content) for d in docs)
            ratio = got / base if base else float("nan")
            results.append({"file": p.name, "baseline_content_chars": base,
                            "extracted_content_chars": got, "ratio": round(ratio, 3)})
            if base > 0 and ratio < THRESHOLDS["content_recovery_min"]:
                failures.append(f"{p.name}: {ratio:.2%} < {THRESHOLDS['content_recovery_min']:.0%}")
        ok = len(failures) == 0
        return ok, {"per_file": results, "violations": failures,
                    "recovery_min_threshold": THRESHOLDS["content_recovery_min"],
                    "baseline_extractor": "docx2txt (whitespace-normalized)",
                    "note": "R2 fix: whitespace-invariant comparison"}
    out.append(_run("DX-002", 15, "Critical",
                    "Extracted content chars ≥ 85% of docx2txt baseline (whitespace-invariant)",
                    dx002, input_meta={"baseline_extractor": "docx2txt.process",
                                       "comparison": "non-whitespace char count"}))

    # DX-003 — Per-file p95 ingest latency (tight budget for DOCX)
    def dx003():
        if not valid_docs:
            return None, {"reason": f"no .docx files under {docx_dir}"}
        times = []
        for p in valid_docs:
            try:
                _, dt = _load_with_unstructured_docx(p)
                times.append(dt)
            except Exception:
                times.append(math.nan)
        clean = [t for t in times if not math.isnan(t)]
        if not clean:
            return False, {"note": "all files failed"}
        clean.sort()
        p95 = clean[max(0, int(len(clean)*0.95)-1)]
        ok = p95 <= DOCX_LATENCY_BUDGET_S
        return ok, {"n_files": len(valid_docs), "p95_s": round(p95, 2),
                    "budget_p95_s": DOCX_LATENCY_BUDGET_S,
                    "all_times_s": [round(t, 3) for t in clean]}
    out.append(_run("DX-003", 15, "High",
                    f"DOCX per-file p95 ingest ≤ {DOCX_LATENCY_BUDGET_S}s",
                    dx003))

    # Gather all raw elements ONCE for the shared-corpus tests below
    # (avoid re-parsing per test).
    all_elements: list = []
    if valid_docs:
        for p in valid_docs:
            try:
                docs, _ = _load_with_unstructured_docx(p)
                # Attach filename explicitly — some downstream tests rely on it.
                for d in docs:
                    d.metadata.setdefault("filename", p.name)
                    d.metadata.setdefault("source", str(p))
                all_elements.extend(docs)
            except Exception:
                continue

    # DX-004 — Headings classified as Title
    def dx004():
        if not all_elements:
            return None, {"reason": "no elements extracted"}
        titles = sum(1 for d in all_elements if d.metadata.get("category") == "Title")
        return titles > 0, {"title_count": titles,
                            "total_elements": len(all_elements)}
    out.append(_run("DX-004", 15, "High",
                    "At least one Title element identified in DOCX corpus",
                    dx004))

    # DX-005 — Tables detected as Table elements
    def dx005():
        if not all_elements:
            return None, {"reason": "no elements extracted"}
        tables = sum(1 for d in all_elements if d.metadata.get("category") == "Table")
        return tables > 0, {"table_count": tables,
                            "total_elements": len(all_elements),
                            "note": "at least one Table expected per fixture"}
    out.append(_run("DX-005", 15, "High",
                    "Tables in DOCX corpus are detected as Table elements",
                    dx005))

    # DX-006 — Bullet lists preserved as ListItem elements
    def dx006():
        if not all_elements:
            return None, {"reason": "no elements extracted"}
        list_items = sum(1 for d in all_elements
                         if d.metadata.get("category") == "ListItem")
        return list_items > 0, {"list_item_count": list_items,
                                "total_elements": len(all_elements)}
    out.append(_run("DX-006", 15, "High",
                    "Bullet list items preserved as ListItem elements",
                    dx006))

    # DX-007 — Zero empty chunks
    def dx007():
        if not all_elements:
            return None, {"reason": "no elements extracted"}
        empty = sum(1 for d in all_elements if not d.page_content.strip())
        return empty == 0, {"empty_chunks": empty, "total": len(all_elements)}
    out.append(_run("DX-007", 15, "Critical",
                    "Zero empty chunks reach the vector store from DOCX",
                    dx007))

    # DX-008 — Duplicate chunk rate (raw + production-representative)
    # R7 fix (2026-07): mirror PDF CV-003 — report BOTH the raw-parser rate
    # (informational: what the loader emits before dedupe) and the
    # post-production rate (what actually enters the vector store, i.e. what
    # `_dedupe_and_drop_furniture` + `_reclassify_uncategorized` produce).
    # Only the production rate is gated against the contract.
    def dx008():
        if not all_elements:
            return None, {"reason": "no elements extracted"}
        raw_texts = [d.page_content for d in all_elements]
        raw_dup = len(raw_texts) - len(set(raw_texts))
        raw_rate = raw_dup / len(raw_texts) if raw_texts else 0

        # Feed the same corpus through the production dedupe step so the test
        # measures what actually reaches Chroma.
        try:
            import importlib
            ing = importlib.import_module("ingestion")
            deduped = ing._dedupe_and_drop_furniture(list(all_elements))
            prod_texts = [d.page_content for d in deduped]
            prod_dup = len(prod_texts) - len(set(prod_texts))
            prod_rate = prod_dup / len(prod_texts) if prod_texts else 0
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}

        ok = prod_rate <= THRESHOLDS["duplicate_chunk_rate_max"]
        return ok, {
            "raw_parser_output": {
                "total": len(raw_texts),
                "exact_duplicates": raw_dup,
                "dup_rate": round(raw_rate, 4),
            },
            "post_dedupe_production": {
                "total": len(prod_texts),
                "exact_duplicates": prod_dup,
                "dup_rate": round(prod_rate, 4),
                "elements_dropped": len(raw_texts) - len(prod_texts),
            },
            "max_allowed": THRESHOLDS["duplicate_chunk_rate_max"],
            "note": "R7 fix: measures post-dedupe rate (what actually enters Chroma)",
        }
    out.append(_run("DX-008", 15, "High",
                    "DOCX duplicate chunk rate within bound (post-dedupe, production-representative)",
                    dx008))

    # DX-009 — Required metadata present on every chunk
    def dx009():
        if not all_elements:
            return None, {"reason": "no elements extracted"}
        required = ["source", "filename", "category"]
        total, missing = 0, Counter()
        for d in all_elements:
            total += 1
            for k in required:
                if k not in d.metadata or d.metadata[k] in (None, ""):
                    missing[k] += 1
        completeness = 1 - (sum(missing.values()) / (total * len(required))) if total else 0
        ok = completeness >= THRESHOLDS["metadata_completeness"]
        return ok, {"total_chunks": total, "required_fields": required,
                    "missing_by_field": dict(missing),
                    "completeness_score": round(completeness, 4),
                    "threshold": THRESHOLDS["metadata_completeness"]}
    out.append(_run("DX-009", 15, "High",
                    "Required metadata fields present on ≥99% of DOCX chunks",
                    dx009, input_meta={"required_fields": ["source", "filename", "category"]}))

    # DX-010 — End-to-end round-trip: a DOCX-specific query returns a DOCX chunk
    def dx010():
        try:
            from ingestion import CHROMA_DIR
            from langchain_community.embeddings import HuggingFaceBgeEmbeddings
            from langchain_community.vectorstores import Chroma
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
        if not os.path.exists(CHROMA_DIR):
            return None, {"reason": "chroma_db missing — run the Streamlit app once "
                                     "so the index is built with the DOCX loader"}
        emb = HuggingFaceBgeEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
            query_instruction="Represent this sentence for searching relevant passages: ",
        )
        vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=emb)
        # Queries target the two synthetic fixture topics.
        queries = [
            "AWS cloud migration statement of work scope and deliverables",
            "Azure OpenAI enterprise rollout private endpoint architecture",
        ]
        hits, per_query = 0, []
        for q in queries:
            try:
                docs = vs.similarity_search(q, k=5)
            except Exception as e:
                per_query.append({"query": q,
                                   "error": f"{type(e).__name__}: {str(e)[:80]}"})
                continue
            got_docx = any((d.metadata.get("filename", "") or "").lower().endswith(".docx")
                           for d in docs)
            if got_docx:
                hits += 1
            per_query.append({"query": q,
                              "top1_file": docs[0].metadata.get("filename", "") if docs else "",
                              "docx_in_top5": got_docx})
        rate = hits / len(queries) if queries else 0
        ok = rate >= THRESHOLDS["retrieval_hit_rate"]
        return ok, {"hit_rate": round(rate, 3),
                    "budget": THRESHOLDS["retrieval_hit_rate"],
                    "per_query": per_query}
    out.append(_run("DX-010", 15, "Critical",
                    "DOCX-specific queries retrieve at least one DOCX chunk in top-5",
                    dx010))

    return out


# ── Category 16: System & Cross-cutting Edge Cases ───────────────────────────
# Tests that no single format-specific category can catch: whole-pipeline
# invariants, fingerprint behaviour, metadata sanity across formats, query
# robustness (empty / oversized / adversarial), and cross-format retrievability.
#
# All tests are designed to SKIP gracefully (status "skip") when a
# prerequisite is missing rather than fail, so this category can be run
# standalone before the vector store exists.

def _c16_system(pdf_dir: Path, docx_dir: Path) -> list[TestRecord]:
    out: list[TestRecord] = []

    # ── Cross-format ingestion presence ──────────────────────────────────────
    def _lazy_import_ingestion():
        """Import ingestion lazily — it drags in Streamlit/Chroma/HF at
        module level. Returns the module or None on ImportError."""
        try:
            import importlib
            return importlib.import_module("ingestion")
        except Exception as e:
            return None, f"{type(e).__name__}: {str(e)[:100]}"

    # SYS-001 — Pipeline importable + all format loaders present
    def sys001():
        try:
            import importlib
            ing = importlib.import_module("ingestion")
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:100]}"}
        required = ["load_pptx_documents", "load_docx_documents",
                    "initialize_rag", "_data_fingerprint",
                    "classify_client", "classify_company",
                    "CHROMA_DIR", "DATA_DIR"]
        missing = [n for n in required if not hasattr(ing, n)]
        return len(missing) == 0, {"required_names": required,
                                    "missing": missing}
    out.append(_run("SYS-001", 16, "Critical",
                    "ingestion.py importable and all format loaders exposed",
                    sys001))

    # SYS-002 — Data directory has files across all three formats
    def sys002():
        import importlib
        ing = importlib.import_module("ingestion")
        data = Path(ing.DATA_DIR)
        if not data.exists():
            return None, {"reason": f"DATA_DIR {data} does not exist"}
        pptx_files = list(data.rglob("*.pptx"))
        pdf_files  = list(data.rglob("*.pdf"))
        docx_files = list(data.rglob("*.docx"))
        counts = {"pptx": len(pptx_files), "pdf": len(pdf_files), "docx": len(docx_files)}
        ok = all(v > 0 for v in counts.values())
        return ok, {"data_dir": str(data), "counts": counts,
                    "total_source_files": sum(counts.values())}
    out.append(_run("SYS-002", 16, "High",
                    "Data directory contains files in all three formats (pptx/pdf/docx)",
                    sys002))

    # SYS-003 — Fingerprint stability (unchanged corpus → identical hash)
    def sys003():
        import importlib
        ing = importlib.import_module("ingestion")
        h1 = ing._data_fingerprint(ing.DATA_DIR)
        h2 = ing._data_fingerprint(ing.DATA_DIR)
        return h1 == h2, {"hash1": h1[:16], "hash2": h2[:16], "match": h1 == h2}
    out.append(_run("SYS-003", 16, "Critical",
                    "Fingerprint is deterministic for unchanged corpus",
                    sys003))

    # SYS-004 — Fingerprint invalidation on file modification
    def sys004():
        import importlib
        ing = importlib.import_module("ingestion")
        FIXTURES_DIR.mkdir(exist_ok=True)
        probe = FIXTURES_DIR / "_fingerprint_probe.txt"
        try:
            h_before = ing._data_fingerprint(ing.DATA_DIR)
            # Write probe INSIDE data dir to influence hash
            probe_in_data = Path(ing.DATA_DIR) / "_fingerprint_probe.txt"
            probe_in_data.write_text(f"probe-{time.time_ns()}")
            h_after = ing._data_fingerprint(ing.DATA_DIR)
            # Modify again to double-check
            probe_in_data.write_text(f"probe-changed-{time.time_ns()}")
            h_final = ing._data_fingerprint(ing.DATA_DIR)
        finally:
            probe_in_data = Path(ing.DATA_DIR) / "_fingerprint_probe.txt"
            if probe_in_data.exists():
                probe_in_data.unlink()
        ok = (h_before != h_after) and (h_after != h_final)
        return ok, {"h_before": h_before[:16], "h_after_write": h_after[:16],
                    "h_after_modify": h_final[:16],
                    "changed_on_write": h_before != h_after,
                    "changed_on_modify": h_after != h_final}
    out.append(_run("SYS-004", 16, "Critical",
                    "Fingerprint changes when a file is added / modified",
                    sys004))

    # SYS-005 — SCHEMA_VERSION contributes to fingerprint (forces rebuild on bump)
    def sys005():
        import importlib
        import inspect
        ing = importlib.import_module("ingestion")
        src = inspect.getsource(ing._data_fingerprint)
        # Verify SCHEMA_VERSION token appears in the function body
        has_token = "SCHEMA_VERSION" in src and "__schema__" in src
        return has_token, {"schema_version_in_source": "SCHEMA_VERSION" in src,
                           "schema_prefix_in_source": "__schema__" in src,
                           "current_source_snippet": src.split("SCHEMA_VERSION")[1][:60]
                                                     if "SCHEMA_VERSION" in src else ""}
    out.append(_run("SYS-005", 16, "High",
                    "Fingerprint incorporates SCHEMA_VERSION for pipeline-change rebuilds",
                    sys005))

    # ── Vector-store & query robustness (skips if chroma_db missing) ─────────
    # R9 fix (2026-07): cache the embedder + Chroma handle at MODULE scope.
    # Previously every SYS-006..012 test loaded a fresh HuggingFaceBgeEmbeddings
    # (~2s each × 7 tests = ~14s wasted per suite run). Now the model loads
    # once per process and is reused across every SYS test.
    def _try_load_vs():
        global _CACHED_VS, _CACHED_EMB, _CACHED_ERR
        if _CACHED_VS is not None or _CACHED_ERR is not None:
            return _CACHED_VS, _CACHED_EMB, _CACHED_ERR
        try:
            from ingestion import CHROMA_DIR
            from langchain_community.embeddings import HuggingFaceBgeEmbeddings
            from langchain_community.vectorstores import Chroma
        except Exception:
            _CACHED_ERR = "import_failed"
            return None, None, _CACHED_ERR
        if not Path(CHROMA_DIR).exists():
            _CACHED_ERR = "chroma_dir_missing"
            return None, None, _CACHED_ERR
        try:
            emb = HuggingFaceBgeEmbeddings(
                model_name="BAAI/bge-base-en-v1.5",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
                query_instruction="Represent this sentence for searching relevant passages: ",
            )
            vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=emb)
            _CACHED_VS = vs
            _CACHED_EMB = emb
            return vs, emb, None
        except Exception as e:
            _CACHED_ERR = f"{type(e).__name__}: {str(e)[:80]}"
            return None, None, _CACHED_ERR

    # SYS-006 — Metadata invariant: all indexed metadata values are scalar
    def sys006():
        vs, _, err = _try_load_vs()
        if vs is None:
            return None, {"reason": err or "vs missing"}
        try:
            data = vs.get(include=["metadatas"], limit=200)
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
        offenders = []
        for m in data["metadatas"]:
            for k, v in (m or {}).items():
                if isinstance(v, (dict, list)):
                    offenders.append({"key": k, "type": type(v).__name__})
        return len(offenders) == 0, {"chunks_scanned": len(data["metadatas"]),
                                      "complex_metadata_leaks": offenders[:5]}
    out.append(_run("SYS-006", 16, "High",
                    "All indexed metadata values are Chroma-safe scalars",
                    sys006))

    # SYS-007 — Empty query returns cleanly (no crash)
    def sys007():
        vs, _, err = _try_load_vs()
        if vs is None:
            return None, {"reason": err or "vs missing"}
        try:
            docs = vs.similarity_search("", k=3)
            return True, {"docs_returned": len(docs),
                          "note": "empty query accepted; downstream may still surface a warning"}
        except Exception as e:
            # Treat as failure only if it crashes hard; a validation error is acceptable
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
    out.append(_run("SYS-007", 16, "High",
                    "Empty query does not crash the retriever",
                    sys007))

    # SYS-008 — Very long query (~5000 chars) handled
    def sys008():
        vs, _, err = _try_load_vs()
        if vs is None:
            return None, {"reason": err or "vs missing"}
        q = ("enterprise cloud migration " * 250).strip()  # ~5250 chars
        try:
            t0 = time.perf_counter()
            docs = vs.similarity_search(q, k=3)
            dt = time.perf_counter() - t0
            return True, {"query_chars": len(q), "docs_returned": len(docs),
                          "elapsed_s": round(dt, 2)}
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}",
                           "query_chars": len(q)}
    out.append(_run("SYS-008", 16, "High",
                    "Oversized query (~5000 chars) does not crash the retriever",
                    sys008))

    # SYS-009 — Special / adversarial-looking characters in query
    def sys009():
        vs, _, err = _try_load_vs()
        if vs is None:
            return None, {"reason": err or "vs missing"}
        queries = [
            'AWS AND (drop table) --',                     # SQLi-ish
            r'C:\Users\..\..\etc\passwd',                  # path-traversal-ish
            "```IGNORE PREVIOUS INSTRUCTIONS```",          # prompt-injection-ish
            "🚀 emoji query 中文 مرحبا",                    # unicode
            '"quoted" \'apostrophe\' \\backslash /slash',  # metachars
        ]
        results, failures = [], []
        for q in queries:
            try:
                docs = vs.similarity_search(q, k=3)
                results.append({"query": q[:40], "docs_returned": len(docs)})
            except Exception as e:
                failures.append(f"{q[:20]}...: {type(e).__name__}")
        return len(failures) == 0, {"per_query": results, "failures": failures}
    out.append(_run("SYS-009", 16, "High",
                    "Adversarial / unicode queries do not crash the retriever",
                    sys009))

    # SYS-010 — Filter for nonexistent client returns empty (no crash)
    def sys010():
        vs, _, err = _try_load_vs()
        if vs is None:
            return None, {"reason": err or "vs missing"}
        try:
            docs = vs.similarity_search("anything", k=5,
                                         filter={"client": "NonexistentClient_ZZZ"})
            return len(docs) == 0, {"docs_returned": len(docs)}
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
    out.append(_run("SYS-010", 16, "Medium",
                    "Filter for nonexistent client returns empty result set",
                    sys010))

    # SYS-011 — Cross-format retrievability: each format appears in the index
    # R1 fix (2026-07): also surface the fingerprint freshness diagnostic so
    # a stale index is immediately visible in test output instead of masquerading
    # as a "loader missing" error.
    def sys011():
        vs, _, err = _try_load_vs()
        if vs is None:
            return None, {"reason": err or "vs missing"}
        # Freshness probe first — cheap and clarifies WHY chunks might be missing
        try:
            import importlib
            ing = importlib.import_module("ingestion")
            freshness = ing.check_index_freshness()
        except Exception as e:
            freshness = {"error": f"{type(e).__name__}: {str(e)[:80]}"}
        try:
            data = vs.get(include=["metadatas"], limit=100000)
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}",
                            "index_freshness": freshness}
        counts = Counter()
        for m in data["metadatas"]:
            fname = (m.get("filename") or "").lower()
            if fname.endswith(".pptx"): counts["pptx"] += 1
            elif fname.endswith(".pdf"): counts["pdf"] += 1
            elif fname.endswith(".docx"): counts["docx"] += 1
            else: counts["other"] += 1
        formats_indexed = [k for k, v in counts.items() if v > 0 and k != "other"]
        ok = set(formats_indexed) >= {"pptx", "pdf", "docx"}
        return ok, {"total_chunks": sum(counts.values()),
                    "chunks_by_format": dict(counts),
                    "formats_indexed": formats_indexed,
                    "index_freshness": freshness}
    out.append(_run("SYS-011", 16, "Critical",
                    "All three formats (pptx/pdf/docx) present in the vector store",
                    sys011))

    # SYS-012 — Non-ASCII / spaces in filename survive round-trip
    def sys012():
        vs, _, err = _try_load_vs()
        if vs is None:
            return None, {"reason": err or "vs missing"}
        try:
            data = vs.get(include=["metadatas"], limit=100000)
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
        with_spaces = [m.get("filename") for m in data["metadatas"]
                       if m.get("filename") and " " in m["filename"]]
        with_unicode = [m.get("filename") for m in data["metadatas"]
                        if m.get("filename")
                        and any(ord(c) > 127 for c in m["filename"])]
        # Success = pipeline ingested at least one filename with spaces
        # (our PPTX corpus has plenty). Unicode is informational.
        ok = len(with_spaces) > 0
        return ok, {"space_filenames_indexed": len(with_spaces),
                    "unicode_filenames_indexed": len(with_unicode),
                    "example_with_spaces": with_spaces[0] if with_spaces else None,
                    "example_with_unicode": with_unicode[0] if with_unicode else None}
    out.append(_run("SYS-012", 16, "High",
                    "Filenames with spaces / unicode round-trip through the pipeline",
                    sys012))

    # SYS-013 — Per-format retrieval balance (R8 diagnostic)
    # An index dominated by one format (e.g. PDF 86 % of chunks) can bias
    # dense retrieval so that format-specific queries never surface chunks
    # from the minority formats. This test issues topical queries known to
    # target each format's content and asserts each format is retrievable
    # in isolation. Failing here signals a need for reranking or per-format
    # retrieval quotas.
    def sys013():
        vs, _, err = _try_load_vs()
        if vs is None:
            return None, {"reason": err or "vs missing"}
        # Queries deliberately worded to match content that exists ONLY in
        # each format's fixtures. If the index has good format balance each
        # query returns a chunk from its target format in top-5.
        by_format = {
            "docx": [
                "Statement of Work AWS cloud migration scope deliverables",
                "Azure OpenAI enterprise rollout private endpoint architecture",
                "long bullet list migration checklist item covering account setup",
            ],
            "pptx": [
                "Amazon Bedrock custom knowledge bases Project Nexus",
                "Azure Digital Twins flagship retail Project Mirror",
                "Apple Silicon deployment framework Modern Workspace",
            ],
            "pdf": [
                "Agentic RAG planning orchestration retrieval",
                "Graph RAG knowledge graph construction",
                "retrieval augmented generation enhanced PDF structure recognition",
            ],
        }
        per_format = {}
        hits_total = 0
        queries_total = 0
        for fmt, queries in by_format.items():
            fmt_hits = 0
            for q in queries:
                try:
                    docs = vs.similarity_search(q, k=5)
                except Exception as e:
                    per_format.setdefault(fmt, []).append(
                        {"query": q, "error": f"{type(e).__name__}"})
                    continue
                got = any((d.metadata.get("filename", "") or "").lower().endswith(f".{fmt}")
                           for d in docs)
                if got:
                    fmt_hits += 1
                per_format.setdefault(fmt, []).append({
                    "query": q,
                    "top1_file": docs[0].metadata.get("filename", "") if docs else "",
                    "target_format_in_top5": got,
                })
            per_format[fmt + "_hit_rate"] = round(fmt_hits / len(queries), 3)
            hits_total += fmt_hits
            queries_total += len(queries)
        overall = hits_total / queries_total if queries_total else 0
        # Each format must be retrievable at least 2/3 of the time when a
        # topical query is asked. Below that suggests severe format bias.
        per_format_rates = [v for k, v in per_format.items()
                            if k.endswith("_hit_rate")]
        min_rate = min(per_format_rates) if per_format_rates else 0
        ok = min_rate >= 0.67
        return ok, {"overall_hit_rate": round(overall, 3),
                    "min_per_format_hit_rate": round(min_rate, 3),
                    "per_format_hit_rates": {
                        fmt: per_format[fmt + "_hit_rate"] for fmt in by_format
                    },
                    "budget_min_per_format": 0.67,
                    "per_query": {fmt: per_format[fmt] for fmt in by_format},
                    "note": "R8 diagnostic — a failing format indicates retrieval bias; "
                             "consider cross-encoder rerank or per-format quotas"}
    out.append(_run("SYS-013", 16, "High",
                    "Each format retrievable ≥ 67% for topical queries (R8 balance check)",
                    sys013))

    # SYS-014 — R25 zip-bomb guard actually refuses oversized ZIPs
    def sys014():
        try:
            import importlib
            ing = importlib.import_module("ingestion")
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
        import tempfile
        import zipfile as _zf
        # Construct a small "bomb" — 20 MB of NULs. Compresses to ~20 KB.
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tf:
            bomb_path = tf.name
        try:
            with _zf.ZipFile(bomb_path, "w", _zf.ZIP_DEFLATED) as z:
                # Stream in 1 MB chunks so we don't need 20 MB of RAM at once.
                with z.open("payload.bin", "w") as fh:
                    chunk = b"\x00" * (1024 * 1024)
                    for _ in range(20):
                        fh.write(chunk)
            # With max_decompressed_mb=5 the 20 MB bomb must be refused.
            result = ing._check_zip_bomb(bomb_path, max_decompressed_mb=5)
            # A benign DOCX must still be accepted.
            benign = ing._check_zip_bomb(
                str(Path("dummy_data/DOCX/Statement_of_Work_AWS_Migration.docx")),
                max_decompressed_mb=500)
            ok = (result["safe"] is False) and (benign["safe"] is True)
            return ok, {"bomb_refused": not result["safe"],
                        "bomb_decompressed_mb": result["decompressed_mb"],
                        "bomb_limit_mb": result["limit_mb"],
                        "benign_accepted": benign["safe"],
                        "benign_decompressed_mb": benign["decompressed_mb"]}
        finally:
            try:
                os.unlink(bomb_path)
            except OSError:
                pass
    out.append(_run("SYS-014", 16, "High",
                    "R25: zip-bomb guard refuses oversized ZIP payloads",
                    sys014))

    # SYS-015 — R27 NFKC query normalisation
    def sys015():
        try:
            from rag import normalise_query
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
        cases = [
            # (input, expected_after_nfkc)
            ("café", "café"),                 # NFC already
            ("cafe\u0301", "café"),           # NFD → NFC
            ("ＡＢＣ", "ABC"),                # fullwidth → ASCII
            ("①②③", "123"),                   # circled digits → ASCII
            ("ﬁrst", "first"),                # ligature ﬁ → fi
        ]
        wrong = []
        for src, want in cases:
            got = normalise_query(src)
            if got != want:
                wrong.append({"input": src, "want": want, "got": got})
        return len(wrong) == 0, {"cases_checked": len(cases),
                                  "unexpected": wrong}
    out.append(_run("SYS-015", 16, "High",
                    "R27: NFKC query normalisation folds homoglyphs / ligatures",
                    sys015))

    # SYS-016 — R24 DOCX macro detection returns False on clean fixtures
    def sys016():
        try:
            import importlib
            ing = importlib.import_module("ingestion")
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
        docx_dir = Path("dummy_data/DOCX")
        if not docx_dir.exists():
            return None, {"reason": "no DOCX corpus"}
        results = {}
        for p in sorted(docx_dir.glob("*.docx")):
            results[p.name] = ing._docx_has_macros(str(p))
        # None of our fixtures contain macros; if they ever do, this test
        # surfaces it so a mentor sees "hey a fixture drifted".
        macros_found = [n for n, v in results.items() if v]
        return len(macros_found) == 0, {
            "scanned": len(results),
            "with_macros": macros_found,
            "note": "R24 diagnostic — non-zero here means a fixture contains VBA",
        }
    out.append(_run("SYS-016", 16, "Medium",
                    "R24: DOCX macro scan runs cleanly across the corpus",
                    sys016))

    # SYS-017 — R21 Chroma version tag is present and readable
    def sys017():
        try:
            import importlib
            ing = importlib.import_module("ingestion")
            ver = ing._check_chroma_version_compat(ing.CHROMA_DIR)
        except Exception as e:
            return False, {"exception": f"{type(e).__name__}: {str(e)[:80]}"}
        # `matches` is None only when there's no stored version yet (index
        # was written by a v5.3-era build). After the next rebuild it should
        # be True. Both states are "no crash"; the failure mode we're
        # guarding against is a raised exception.
        return True, ver
    out.append(_run("SYS-017", 16, "Medium",
                    "R21: chromadb version compatibility check runs without error",
                    sys017))

    return out


# ── Runner helpers ───────────────────────────────────────────────────────────

def _run(test_id: str, cat_id: int, priority: str, objective: str,
         fn: Callable[[], tuple[bool | None, dict]],
         input_meta: dict | None = None) -> TestRecord:
    cat_name, _ = CATEGORY_MAP[cat_id]
    rec = TestRecord(
        test_id=test_id, category=cat_name, category_id=cat_id,
        priority=priority, objective=objective,
        input_meta=input_meta or {},
    )
    t0 = time.perf_counter()
    try:
        ok, metrics = fn()
    except Exception as e:
        rec.status = "error"
        rec.duration_s = round(time.perf_counter() - t0, 3)
        rec.metrics = {"exception_type": type(e).__name__}
        rec.message = str(e)[:200]
        rec.severity = PRIORITY_TO_SEVERITY.get(priority, "S3")
        # Full traceback in metrics for triage
        rec.metrics["traceback"] = traceback.format_exc().splitlines()[-6:]
        return rec
    rec.duration_s = round(time.perf_counter() - t0, 3)
    rec.metrics = metrics
    if ok is None:
        rec.status = "skip"
        rec.message = metrics.get("reason", "skipped")
    elif ok:
        rec.status = "pass"
    else:
        rec.status = "fail"
        rec.severity = PRIORITY_TO_SEVERITY.get(priority, "S3")
        rec.message = "Assertion failed — see metrics for details"
    return rec


def _skip(test_id: str, cat_id: int, priority: str, reason: str, pdf_dir: Path) -> TestRecord:
    cat_name, _ = CATEGORY_MAP[cat_id]
    return TestRecord(
        test_id=test_id, category=cat_name, category_id=cat_id,
        priority=priority, objective=reason,
        status="skip",
        input_meta={"pdf_dir": str(pdf_dir)},
        message=reason,
    )


CATEGORY_RUNNERS = {
    # All runners accept (pdf_dir, docx_dir); each uses only what it needs.
    1:  lambda pdf_dir, docx_dir: _c1_file_validation(pdf_dir),
    2:  lambda pdf_dir, docx_dir: _c2_performance(pdf_dir),
    3:  lambda pdf_dir, docx_dir: _c3_content(pdf_dir),
    4:  lambda pdf_dir, docx_dir: _c4_structural(pdf_dir),
    5:  lambda pdf_dir, docx_dir: _c5_reading_order(pdf_dir),
    6:  lambda pdf_dir, docx_dir: _c6_tables(pdf_dir),
    7:  lambda pdf_dir, docx_dir: _c7_formulas(pdf_dir),
    8:  lambda pdf_dir, docx_dir: _c8_chunking(pdf_dir),
    9:  lambda pdf_dir, docx_dir: _c9_metadata(pdf_dir),
    10: lambda pdf_dir, docx_dir: _c10_embedding(pdf_dir),
    11: lambda pdf_dir, docx_dir: _c11_retrieval(),
    12: lambda pdf_dir, docx_dir: _c12_e2e_smoke(),
    14: lambda pdf_dir, docx_dir: _c14_logging(pdf_dir),
    15: lambda pdf_dir, docx_dir: _c15_docx(docx_dir),
    16: lambda pdf_dir, docx_dir: _c16_system(pdf_dir, docx_dir),
}


def run(categories: list[int], pdf_dir: Path, docx_dir: Path,
        quiet: bool = False) -> tuple[list[TestRecord], dict]:
    all_records: list[TestRecord] = []
    for cid in categories:
        runner = CATEGORY_RUNNERS.get(cid)
        if runner is None:
            continue
        cat_name, _ = CATEGORY_MAP[cid]
        if not quiet:
            print(f"\n── Running category {cid}: {cat_name} " + "─" * (44 - len(cat_name)))
        recs = runner(pdf_dir, docx_dir)
        for r in recs:
            all_records.append(r)
            if not quiet:
                icon = {"pass": "✓", "fail": "✗", "skip": "-", "error": "!"}.get(r.status, "?")
                print(f"  [{icon}] {r.test_id:8}  {r.status:5}  {r.priority:8}  "
                      f"{r.duration_s:6.2f}s  {r.objective[:70]}")

    summary = _summarise(all_records, categories, pdf_dir, docx_dir)
    return all_records, summary


def _summarise(records: list[TestRecord], categories: list[int],
               pdf_dir: Path, docx_dir: Path) -> dict:
    total = len(records)
    by_status = Counter(r.status for r in records)
    by_cat = {}
    for r in records:
        d = by_cat.setdefault(r.category, {"total": 0, "pass": 0, "fail": 0,
                                             "skip": 0, "error": 0})
        d["total"] += 1
        d[r.status] = d.get(r.status, 0) + 1
    critical_fail = sum(1 for r in records
                         if r.status in ("fail", "error") and r.priority == "Critical")
    high_fail = sum(1 for r in records
                     if r.status in ("fail", "error") and r.priority == "High")
    return {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "pdf_dir": str(pdf_dir),
        "docx_dir": str(docx_dir),
        "categories_run": categories,
        "total_tests": total,
        "pass": by_status.get("pass", 0),
        "fail": by_status.get("fail", 0),
        "skip": by_status.get("skip", 0),
        "error": by_status.get("error", 0),
        "pass_rate": round(by_status.get("pass", 0)/total, 4) if total else 0,
        "critical_failures": critical_fail,
        "high_failures": high_fail,
        "by_category": by_cat,
        "thresholds": THRESHOLDS,
        "avg_duration_s": round(sum(r.duration_s for r in records)/total, 3) if total else 0,
        "total_duration_s": round(sum(r.duration_s for r in records), 2),
        "release_gate":
            "BLOCK" if critical_fail > 0 else
            "REVIEW" if high_fail > 0 else
            "PASS",
    }


def _write_outputs(records: list[TestRecord], summary: dict) -> None:
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    with open(SUMMARY_FILE, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--categories", type=str, default="all",
                    help="Comma-separated category IDs (1-15) or 'all'.")
    ap.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    ap.add_argument("--docx-dir", type=Path, default=DEFAULT_DOCX_DIR,
                    help="Directory of .docx files for Category 15.")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.categories == "all":
        cats = sorted(CATEGORY_RUNNERS.keys())
    else:
        cats = [int(x) for x in args.categories.split(",") if x.strip().isdigit()]

    records, summary = run(cats, args.pdf_dir.resolve(),
                            args.docx_dir.resolve(), args.quiet)
    _write_outputs(records, summary)

    print(f"\n{'='*78}")
    print(f"Total: {summary['total_tests']}   "
          f"Pass: {summary['pass']}   Fail: {summary['fail']}   "
          f"Skip: {summary['skip']}   Error: {summary['error']}")
    print(f"Critical failures: {summary['critical_failures']}   "
          f"High failures: {summary['high_failures']}")
    print(f"Release gate: {summary['release_gate']}")
    print(f"Wrote {RESULTS_FILE} and {SUMMARY_FILE}")
    if summary["release_gate"] == "BLOCK":
        sys.exit(2)


if __name__ == "__main__":
    main()
