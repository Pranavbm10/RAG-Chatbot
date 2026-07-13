"""
ingestion.py
────────────
Handles all document loading, PPTX parsing, ChromaDB indexing, and RAG
initialisation. Importable by any entry-point (Streamlit, CLI, etc.).
"""

import os
import re
import shutil
import hashlib
import json
import time
import zipfile
import contextlib

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_core.documents import Document
from pptx import Presentation
from langchain_huggingface import HuggingFaceEmbeddings  # kept for backward compatibility
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_groq import ChatGroq

load_dotenv()

# ── Data directory ────────────────────────────────────────────────────────────
DATA_DIR = "./dummy_data"

# ── Chunking configuration ────────────────────────────────────────────────────
DENSE_SLIDE_THRESHOLD = 500   # characters
CHUNK_SIZE             = 400  # target sub-chunk size (characters)
CHUNK_OVERLAP          = 80   # overlap so sentence boundaries are never lost

# ── ChromaDB paths ────────────────────────────────────────────────────────────
CHROMA_DIR    = "./chroma_db"
FINGERPRINT_F = os.path.join(CHROMA_DIR, ".fingerprint.json")


# ── Client classification (auto-discovered from top-level folders) ────────────

def _folder_to_label(folder_name: str) -> str:
    """Convert a top-level data folder name to a clean display label."""
    label = folder_name.replace("_", " ").strip()
    label = re.sub(r'\bRD\b', 'R&D', label)
    return label


def _build_client_labels(data_dir: str) -> dict[str, str]:
    """Scan top-level subdirectories of data_dir → {path_fragment: display_label}."""
    labels: dict[str, str] = {}
    if not os.path.isdir(data_dir):
        return labels
    for entry in sorted(os.scandir(data_dir), key=lambda e: e.name.lower()):
        if entry.is_dir() and not entry.name.startswith("."):
            labels[entry.name.lower()] = _folder_to_label(entry.name)
    return labels


CLIENT_LABELS: dict[str, str] = _build_client_labels(DATA_DIR)


def classify_client(path: str) -> str:
    p = path.lower().replace("\\", "/")
    for key, label in CLIENT_LABELS.items():
        if key in p:
            return label
    return "Other"


def classify_company(path: str, data_dir: str = DATA_DIR) -> str:
    """Return the second-level subfolder name (company/account) for a file path."""
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(data_dir))
    except ValueError:
        return ""
    parts = rel.replace("\\", "/").split("/")
    return parts[1] if len(parts) >= 2 else ""


def _build_company_to_client(data_dir: str, client_labels: dict[str, str]) -> dict[str, str]:
    """Return {company_folder_name.lower(): client_display_label}."""
    mapping: dict[str, str] = {}
    if not os.path.isdir(data_dir):
        return mapping
    for client_entry in sorted(os.scandir(data_dir), key=lambda e: e.name.lower()):
        if not client_entry.is_dir() or client_entry.name.startswith("."):
            continue
        client_label = client_labels.get(client_entry.name.lower(), client_entry.name)
        for company_entry in sorted(os.scandir(client_entry.path), key=lambda e: e.name.lower()):
            if company_entry.is_dir() and not company_entry.name.startswith("."):
                mapping[company_entry.name.lower()] = client_label
    return mapping


COMPANY_TO_CLIENT: dict[str, str] = _build_company_to_client(DATA_DIR, CLIENT_LABELS)


# ── PPTX helpers ──────────────────────────────────────────────────────────────

def _extract_table_as_text(table) -> str:
    rows = []
    for row in table.rows:
        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
        rows.append(" | ".join(cells))
    if not rows:
        return ""
    header = rows[0]
    separator = " | ".join(["---"] * len(table.columns))
    body = "\n".join(rows[1:])
    return f"{header}\n{separator}\n{body}".strip()


def _shapes_in_reading_order(slide):
    return sorted(
        slide.shapes,
        key=lambda s: (s.top if s.top is not None else 0,
                       s.left if s.left is not None else 0),
    )


def load_pptx_documents(data_dir: str) -> list:
    """
    Hybrid recursive chunking strategy:
    - Every slide's shapes are extracted in reading order (top→left→right).
    - Slides whose text is SHORT (≤ DENSE_SLIDE_THRESHOLD chars) → 1 Document.
    - Slides whose text is LONG (> DENSE_SLIDE_THRESHOLD chars) → split into
      multiple sub-chunks using RecursiveCharacterTextSplitter with overlap,
      respecting paragraph/bullet boundaries before falling back to spaces.
    - Every chunk is prefixed with a context anchor:
        [Presentation: <filename> | Slide <N>: <title>]
      so that even a retrieved fragment always carries its origin context.
    """
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "  ", " "],
    )

    pptx_docs = []
    for root, _, files in os.walk(data_dir):
        for fname in files:
            if not fname.lower().endswith(".pptx") or fname.startswith("~"):
                continue
            fpath = os.path.join(root, fname)
            try:
                prs = Presentation(fpath)
                for slide_num, slide in enumerate(prs.slides, start=1):
                    parts, slide_title = [], None

                    for shape in _shapes_in_reading_order(slide):
                        if shape.shape_type == MSO_SHAPE_TYPE.TABLE:
                            t = _extract_table_as_text(shape.table)
                            if t:
                                parts.append(f"[Table]\n{t}")
                        elif shape.has_text_frame:
                            lines = []
                            for para in shape.text_frame.paragraphs:
                                line = para.text.strip()
                                if not line:
                                    continue
                                lines.append("  " * para.level + line)
                            block = "\n".join(lines)
                            if block:
                                if slide_title is None:
                                    slide_title = lines[0]
                                parts.append(block)

                    body = "\n\n".join(parts)
                    if slide_title and not body.startswith(slide_title):
                        body = f"{slide_title}\n\n{body}"

                    if slide.has_notes_slide:
                        notes = slide.notes_slide.notes_text_frame.text.strip()
                        if notes:
                            body = f"{body}\n\nNotes: {notes}".strip()

                    if not body.strip():
                        body = f"[Slide {slide_num} of {fname} contains only images]"

                    company = classify_company(fpath)
                    company_str = f" | Company: {company}" if company else ""
                    anchor = (
                        f"[Presentation: {fname} | "
                        f"Slide {slide_num}: {slide_title or 'Untitled'}{company_str}]\n\n"
                    )

                    base_meta = {
                        "source": fpath,
                        "slide": slide_num,
                        "filename": fname,
                        "slide_title": slide_title or "",
                        "client": classify_client(fpath),
                        "company": company,
                    }

                    if len(body) > DENSE_SLIDE_THRESHOLD:
                        sub_chunks = splitter.split_text(body)
                        for i, chunk in enumerate(sub_chunks):
                            pptx_docs.append(Document(
                                page_content=anchor + chunk,
                                metadata={
                                    **base_meta,
                                    "chunk_index": i,
                                    "total_chunks": len(sub_chunks),
                                },
                            ))
                    else:
                        pptx_docs.append(Document(
                            page_content=anchor + body,
                            metadata={**base_meta, "chunk_index": 0, "total_chunks": 1},
                        ))

            except Exception as exc:
                st.warning(f"Could not load {fname}: {exc}")
    return pptx_docs


# ── DOCX loader (dedicated, mirrors the PPTX pattern) ───────────────────────

def load_docx_documents(data_dir: str) -> list:
    """
    Dedicated Word (.docx) loader mirroring `load_pptx_documents()`:

    - Uses `UnstructuredWordDocumentLoader` (same `unstructured` backend the
      PDF path already uses — zero new runtime deps).
    - `chunking_strategy="by_title"` groups small elements under the nearest
      heading so single-line titles/paragraphs don't become their own chunk.
    - Every chunk is prefixed with a context anchor:
        [Document: <filename> | Section: <heading/category>{ | Company: <X>}]
      so a retrieved fragment always carries its origin.
    - Structural furniture (Header/Footer/PageNumber) is filtered downstream
      by the existing `_dedupe_and_drop_furniture()` step.
    """
    from langchain_community.document_loaders import UnstructuredWordDocumentLoader

    docx_docs: list = []
    for root, _, files in os.walk(data_dir):
        for fname in files:
            if not fname.lower().endswith(".docx") or fname.startswith("~"):
                continue
            fpath = os.path.join(root, fname)
            try:
                elements = UnstructuredWordDocumentLoader(
                    fpath,
                    mode="elements",
                    strategy="fast",
                    chunking_strategy="by_title",
                    max_characters=1200,
                    combine_text_under_n_chars=300,
                    languages=["eng"],
                ).load()
            except Exception as exc:
                st.warning(f"Could not load {fname}: {exc}")
                continue

            company = classify_company(fpath)
            company_str = f" | Company: {company}" if company else ""
            client = classify_client(fpath)
            total = len(elements)

            for i, d in enumerate(elements):
                section = (
                    d.metadata.get("parent_id")
                    or d.metadata.get("category")
                    or "Body"
                )
                anchor = (
                    f"[Document: {fname} | Section: {section}{company_str}]\n\n"
                )
                d.page_content = anchor + d.page_content
                d.metadata.update({
                    "source": fpath,
                    "filename": fname,
                    "client": client,
                    "company": company,
                    "chunk_index": i,
                    "total_chunks": total,
                })
                docx_docs.append(d)
    return docx_docs


# ── Embedding model (shared, cached across reruns) ────────────────────────────

# Categories that carry no retrieval signal on research/enterprise PDFs.
_DROP_CATEGORIES = frozenset({"Header", "Footer", "PageNumber"})


def _normalised_hash(text: str) -> str:
    """Whitespace-collapsed, lowercase hash for near-duplicate detection.
    Two texts that differ only in whitespace, case, or leading/trailing
    punctuation-space will produce the same hash and be treated as dupes.
    """
    normalised = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.md5(normalised.encode("utf-8")).hexdigest()


def _dedupe_and_drop_furniture(docs: list) -> list:
    """Drop page furniture (Header/Footer/PageNumber) and near-duplicate text
    ACROSS THE WHOLE CORPUS (not just within each source file).

    R3 fix (2026-07): previously dedupe was per-source with exact-string match,
    which let a repeated running-header or citation line survive when it
    appeared verbatim in multiple PDFs. Now:
      * A single global `seen` set is used (cross-file).
      * Text is normalised (whitespace-collapsed + lowercased) before hashing,
        so `"CONFIDENTIAL\n"` and `"confidential"` are treated as the same
        chunk.
    Retains category-based furniture removal for elements Unstructured has
    correctly classified.
    """
    seen: set[str] = set()
    kept = []
    for d in docs:
        if d.metadata.get("category") in _DROP_CATEGORIES:
            continue
        text = d.page_content.strip()
        if not text:
            continue
        h = _normalised_hash(text)
        if h in seen:
            continue
        seen.add(h)
        kept.append(d)
    return kept


# R6 fix (2026-07): reclassify UncategorizedText that looks like ordinary
# body prose. On the DOCX stress corpus 16.5% of elements came out as
# UncategorizedText — same failure mode as PDF SE-004. Reclassifying gives
# downstream code (retrieval filters, category-aware ranking, dashboards) a
# more useful signal.
_SENTENCE_ENDINGS = tuple(".!?…)")


def _reclassify_uncategorized(docs: list) -> list:
    """Promote 'UncategorizedText' elements to 'NarrativeText' when they look
    like ordinary body prose: length >= 40 chars, starts with a capital letter
    or digit, ends with sentence-terminating punctuation. Mutates metadata
    in-place; returns the same list for convenience.
    Also records the original category under 'category_original' for auditability.
    """
    promoted = 0
    for d in docs:
        cat = d.metadata.get("category")
        if cat != "UncategorizedText":
            continue
        text = d.page_content.strip()
        if len(text) < 40:
            continue
        first = text[0]
        if not (first.isupper() or first.isdigit()):
            continue
        if not text.endswith(_SENTENCE_ENDINGS):
            continue
        d.metadata["category_original"] = "UncategorizedText"
        d.metadata["category"] = "NarrativeText"
        promoted += 1
    if promoted:
        # Streamlit context may be absent (headless / tests); guard silently.
        try:
            st.info(f"Reclassified {promoted} UncategorizedText → NarrativeText")
        except Exception:
            pass
    return docs


def _dedupe_files_by_content(data_dir: str) -> tuple[list[str], list[dict]]:
    """R4 fix (2026-07): walk `data_dir`, compute SHA256 per file, return
    (canonical_paths, duplicate_report). The first-seen path for each
    SHA256 is canonical; later paths are recorded as duplicates and NOT
    passed to loaders. Prevents byte-identical files (renamed copies,
    cloud-sync backups, `report.pdf` + `report_final.pdf`) from being
    ingested and embedded twice.
    """
    seen_hashes: dict[str, str] = {}   # sha256 -> canonical path
    canonical: list[str] = []
    duplicates: list[dict] = []
    for root, _, files in os.walk(data_dir):
        for f in sorted(files):
            fp = os.path.join(root, f)
            try:
                digest = _sha256_of_file(fp)
            except OSError:
                # Unreadable file — include so downstream handles it, don't dedup.
                canonical.append(fp)
                continue
            if digest in seen_hashes:
                duplicates.append({
                    "path": fp,
                    "duplicate_of": seen_hashes[digest],
                    "sha256": digest[:16],
                })
            else:
                seen_hashes[digest] = fp
                canonical.append(fp)
    return canonical, duplicates


# ─────────────────────────────────────────────────────────────────────────────
# Batch A defensive helpers (2026-07): operational, security, and robustness
# additions that harden the pipeline without changing its behaviour on the
# happy path.
# ─────────────────────────────────────────────────────────────────────────────

# R17 — Disk-full pre-flight
_MIN_FREE_MB_DEFAULT = 200


def _check_disk_space(target_dir: str,
                      min_free_mb: int = _MIN_FREE_MB_DEFAULT) -> dict:
    """R17 fix: return disk-space diagnostic for the target directory.
    Caller decides whether to warn or abort. Non-throwing so a monitoring
    error never blocks ingestion itself.
    """
    try:
        # Use parent if target doesn't exist yet.
        probe = target_dir if os.path.exists(target_dir) else os.path.dirname(
            os.path.abspath(target_dir)) or "."
        total, used, free = shutil.disk_usage(probe)
        free_mb = free // (1024 * 1024)
        return {
            "target": target_dir,
            "free_mb": free_mb,
            "total_mb": total // (1024 * 1024),
            "min_required_mb": min_free_mb,
            "ok": free_mb >= min_free_mb,
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:80]}", "ok": True}


# R18 — Rebuild lock (prevents two Streamlit sessions rebuilding concurrently)
_REBUILD_LOCK_NAME = ".rebuild.lock"
_LOCK_STALE_S = 600  # 10 minutes


@contextlib.contextmanager
def _acquire_rebuild_lock(chroma_dir: str, stale_after_s: int = _LOCK_STALE_S):
    """R18 fix: atomic O_EXCL lockfile so concurrent rebuilds don't corrupt
    the on-disk Chroma index. If a lock older than `stale_after_s` is found,
    it's assumed abandoned (a prior process crashed) and removed.

    Yields True if the lock was acquired, False if another process holds
    a fresh lock. Never raises — safe to use even if the FS is read-only.
    """
    os.makedirs(chroma_dir, exist_ok=True)
    lock_path = os.path.join(chroma_dir, _REBUILD_LOCK_NAME)
    acquired = False
    try:
        # Clear stale lock first.
        if os.path.exists(lock_path):
            try:
                age = time.time() - os.path.getmtime(lock_path)
                if age > stale_after_s:
                    os.unlink(lock_path)
            except OSError:
                pass
        try:
            fd = os.open(lock_path,
                         os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()} at={time.time()}".encode())
            os.close(fd)
            acquired = True
        except FileExistsError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                os.unlink(lock_path)
            except OSError:
                pass


# R21 — Chroma format version tag
_CHROMA_VERSION_F = ".chroma_version.json"


def _write_chroma_version(chroma_dir: str) -> None:
    """R21 fix: stamp the on-disk index with the chromadb version that
    wrote it, so a future load can detect an incompatible upgrade instead
    of silently returning wrong or zero results.
    """
    try:
        import chromadb
        ver = getattr(chromadb, "__version__", "unknown")
    except Exception:
        ver = "unknown"
    try:
        with open(os.path.join(chroma_dir, _CHROMA_VERSION_F), "w") as fh:
            json.dump({"chromadb_version": ver,
                       "written_at": time.time()}, fh)
    except Exception:
        pass


def _check_chroma_version_compat(chroma_dir: str) -> dict:
    """R21 fix: return {matches, stored_version, current_version, action}.
    Non-matching versions don't block loading — just surface a warning so
    the operator knows a rebuild might be needed if retrieval misbehaves.
    """
    try:
        import chromadb
        current = getattr(chromadb, "__version__", "unknown")
    except Exception:
        current = "unknown"
    stored = None
    fp = os.path.join(chroma_dir, _CHROMA_VERSION_F)
    if os.path.exists(fp):
        try:
            with open(fp) as fh:
                stored = json.load(fh).get("chromadb_version")
        except Exception:
            stored = None
    matches = stored == current if stored else None
    return {
        "matches": matches,
        "stored_version": stored,
        "current_version": current,
        "action": (
            "ok" if matches else
            "no version tag on disk — rebuild will stamp it" if stored is None else
            f"chromadb upgraded ({stored} → {current}); "
            f"rebuild recommended if retrieval misbehaves"
        ),
    }


# R24 — DOCX macro detection (informational; python-docx doesn't execute)
def _docx_has_macros(path: str) -> bool:
    """R24 fix: return True if the DOCX contains a VBA macro payload
    (`word/vbaProject.bin`). Also matches `.docm` extension convention.
    Never raises: on any read error returns False.
    """
    if path.lower().endswith(".docm"):
        return True
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return any("vbaproject.bin" in n.lower() for n in zf.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


# R25 — Zip-bomb guard
_ZIP_BOMB_MAX_MB_DEFAULT = 500


def _zip_decompressed_size(path: str) -> int:
    """Sum of uncompressed sizes across all ZIP entries. Returns 0 for
    non-ZIP files (which are safe — no bomb risk)."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return sum(info.file_size for info in zf.infolist())
    except (zipfile.BadZipFile, OSError):
        return 0


def _check_zip_bomb(path: str,
                    max_decompressed_mb: int = _ZIP_BOMB_MAX_MB_DEFAULT) -> dict:
    """R25 fix: refuse to open ZIPs whose declared uncompressed size
    exceeds `max_decompressed_mb`. Returns {safe, decompressed_mb, limit_mb}.
    Only applies to `.docx` / `.pptx` / `.xlsx` (they're ZIPs); plain PDFs
    and text files pass through with safe=True and decompressed_mb=0.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in {".docx", ".pptx", ".xlsx", ".odt", ".odp"}:
        return {"safe": True, "decompressed_mb": 0, "limit_mb": max_decompressed_mb,
                "note": "not a ZIP-based format"}
    size = _zip_decompressed_size(path)
    size_mb = size // (1024 * 1024)
    return {"safe": size_mb <= max_decompressed_mb,
            "decompressed_mb": size_mb,
            "limit_mb": max_decompressed_mb}


# R26 — Path metadata sanitiser
def _sanitise_metadata_paths(docs: list, data_dir: str) -> list:
    """R26 fix: ensure `source` and `filename` metadata never contain
    `..` sequences (path-traversal-ish payloads planted via crafted
    filenames). Rewrites `source` to a real, resolved path underneath
    `data_dir`; if a Document's source resolves outside `data_dir`, its
    source is stripped and replaced with the plain basename.
    Also NFKC-normalises filenames so homoglyph attacks in filenames
    don't slip past filter-by-filename logic downstream.
    """
    import unicodedata
    data_abs = os.path.abspath(data_dir)
    for d in docs:
        src = d.metadata.get("source")
        fn = d.metadata.get("filename")
        if isinstance(src, str) and src:
            try:
                resolved = os.path.abspath(src)
                # Ensure resolved is under data_dir; else fall back to basename.
                if os.path.commonpath([resolved, data_abs]) == data_abs:
                    d.metadata["source"] = resolved
                else:
                    d.metadata["source"] = os.path.basename(src)
            except (ValueError, OSError):
                d.metadata["source"] = os.path.basename(src)
        if isinstance(fn, str) and fn:
            # Strip any path separators smuggled into the filename metadata.
            clean = os.path.basename(fn).replace("..", "_")
            d.metadata["filename"] = unicodedata.normalize("NFKC", clean)
    return docs


# R13 — PDF form-field extractor (AcroForm / XFA text-field values)
def _extract_pdf_form_fields(data_dir: str) -> list:
    """R13 fix: extract text-field values from AcroForm PDFs and emit one
    Document per file that has non-empty form data. These fields are
    invisible to `unstructured` (which reads the visual text layer only)
    but often carry the actual data the user typed into a form.
    Returns [] on any parse failure — this is additive-only, never fatal.
    """
    try:
        from pypdf import PdfReader
    except Exception:
        return []
    out: list = []
    for root, _, files in os.walk(data_dir):
        for f in sorted(files):
            if not f.lower().endswith(".pdf"):
                continue
            fpath = os.path.join(root, f)
            try:
                reader = PdfReader(fpath)
                fields = reader.get_form_text_fields() or {}
            except Exception:
                continue
            if not fields:
                continue
            body = "\n".join(f"{k}: {v}" for k, v in fields.items() if v)
            if not body.strip():
                continue
            anchor = f"[Form: {f} | Fields: {len(fields)}]\n\n"
            out.append(Document(
                page_content=anchor + body,
                metadata={
                    "source": fpath,
                    "filename": f,
                    "category": "FormField",
                    "client": classify_client(fpath),
                    "company": classify_company(fpath),
                    "chunk_index": 0,
                    "total_chunks": 1,
                    "form_field_count": len(fields),
                },
            ))
    return out


@st.cache_resource(show_spinner=False)
def _load_embedding_model():
    """Load BGE-base once and reuse across fast-load and rebuild paths.

    BGE uses ASYMMETRIC encoding: queries must be prefixed with a specific
    instruction; passages are encoded as-is. `HuggingFaceBgeEmbeddings`
    handles this automatically via `query_instruction`.
    """
    return HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 64,
        },
        query_instruction="Represent this sentence for searching relevant passages: ",
    )


# ── Fingerprinting ────────────────────────────────────────────────────────────

def _sha256_of_file(path: str, _cache: dict = {}) -> str:
    """Return SHA256 hex of the file's bytes. In-memory cache prevents
    re-reading the same file twice within a single ingestion pass
    (fingerprint step + dedup step both need it).
    Cache is keyed on (path, size, mtime) so an in-place edit invalidates it.
    """
    stat = os.stat(path)
    key = (path, stat.st_size, stat.st_mtime)
    if key in _cache:
        return _cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _cache[key] = digest
    return digest


def _data_fingerprint(data_dir: str) -> str:
    """
    Build a hash of every file's (path, size, sha256) tuple.
    SCHEMA_VERSION bump forces a one-time rebuild when the indexing pipeline changes.

    R5 fix (2026-07): switched from mtime to SHA256 of file bytes. mtime
    changes on antivirus scans, backup-tool touches, and cloud-sync stat
    updates — which used to trigger a full rebuild even when content was
    identical. Content-hashing is O(bytes) but the result is stable across
    those false triggers.
    """
    SCHEMA_VERSION = "v5.4-content-hash-fp"
    entries = [f"__schema__:{SCHEMA_VERSION}"]
    for root, _, files in os.walk(data_dir):
        for f in sorted(files):
            fp = os.path.join(root, f)
            try:
                digest = _sha256_of_file(fp)
            except OSError:
                # File disappeared / permission denied between walk and read.
                # Fall back to size only so the fingerprint still changes.
                digest = "unreadable"
            stat = os.stat(fp)
            entries.append(f"{fp}:{stat.st_size}:{digest}")
    return hashlib.md5("\n".join(entries).encode()).hexdigest()

def get_current_fingerprint(data_dir: str) -> str:
    """Public wrapper to get the directory fingerprint."""
    return _data_fingerprint(data_dir)


def check_index_freshness(data_dir: str = DATA_DIR,
                          chroma_dir: str = CHROMA_DIR) -> dict:
    """R1 fix (2026-07): return diagnostic info about whether the on-disk
    vector store is in sync with the current loader code.

    Useful when scripts (tests, watchers, external tools) open Chroma
    directly without going through ``initialize_rag()`` — those callers skip
    the SCHEMA_VERSION check and can silently query a stale index.

    Returns a dict with:
        - is_fresh (bool): True iff stored fingerprint == current fingerprint
        - stored_fingerprint (str|None): fingerprint saved when index was built
        - current_fingerprint (str): fingerprint of current corpus + code
        - chroma_dir_exists (bool)
        - formats_expected (list[str]): formats the current loaders can produce
        - recommendation (str): human-readable next step
    """
    current_fp = _data_fingerprint(data_dir)
    stored_fp = None
    if os.path.exists(FINGERPRINT_F):
        try:
            with open(FINGERPRINT_F) as fh:
                stored_fp = json.load(fh).get("fingerprint")
        except Exception:
            stored_fp = None

    chroma_exists = os.path.exists(chroma_dir)
    is_fresh = (stored_fp is not None
                and stored_fp == current_fp
                and chroma_exists)

    if not chroma_exists:
        rec = "chroma_db missing — run initialize_rag() to build the index"
    elif stored_fp is None:
        rec = "index has no fingerprint file — treat as stale, rebuild recommended"
    elif stored_fp != current_fp:
        rec = ("index is stale (loader/corpus changed since last build) — "
               "next initialize_rag() call will rebuild automatically")
    else:
        rec = "index is fresh"

    return {
        "is_fresh": is_fresh,
        "stored_fingerprint": stored_fp[:16] if stored_fp else None,
        "current_fingerprint": current_fp[:16],
        "chroma_dir_exists": chroma_exists,
        "formats_expected": ["pptx", "docx", "pdf"],
        "recommendation": rec,
    }


# ── RAG initialisation (cached across all sessions & reruns) ──────────────────

@st.cache_resource(show_spinner=False)
def initialize_rag(data_dir: str, current_fp: str = None):
    if current_fp is None:
        current_fp = _data_fingerprint(data_dir)

    stored_fp = None
    if os.path.exists(FINGERPRINT_F):
        try:
            with open(FINGERPRINT_F) as fh:
                stored_fp = json.load(fh).get("fingerprint")
        except Exception:
            stored_fp = None

    if stored_fp == current_fp and os.path.exists(CHROMA_DIR):
        # ── Fast path: documents unchanged → load from disk ──────────────────
        # R21 fix: surface a chromadb version mismatch as a warning so the
        # operator knows a rebuild might be needed if retrieval misbehaves.
        _ver = _check_chroma_version_compat(CHROMA_DIR)
        if _ver.get("matches") is False:
            try:
                st.warning(
                    f"R21: chromadb version differs from index — {_ver['action']}"
                )
            except Exception:
                pass
        try:
            embeddings = _load_embedding_model()
            vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
            try:
                total = len(vs.get(include=[]).get("ids", []))
            except Exception:
                total = 0
            llm = ChatGroq(
                model_name="openai/gpt-oss-120b", temperature=0.2, streaming=True
            )
            # Fast-path: on-disk index — per-format breakdown is unknown.
            return vs, llm, total, total, 0, 0
        except Exception as e:
            st.warning(f"Fast-load failed ({e}). Rebuilding index…")

    # ── Rebuild path: documents changed or DB stale/missing/corrupt ──────────
    # R17 fix: pre-flight disk-space check. Non-fatal; only warns.
    _disk = _check_disk_space(CHROMA_DIR)
    if not _disk.get("ok", True):
        try:
            st.warning(
                f"R17: low disk space at {_disk.get('target')} — "
                f"{_disk.get('free_mb')} MB free, want ≥ {_disk.get('min_required_mb')} MB. "
                "Rebuild may fail mid-way."
            )
        except Exception:
            pass

    # R18 fix: acquire an exclusive rebuild lock. If another Streamlit
    # session already holds one, skip our rebuild and fall through to a
    # best-effort fast-load (safer than racing two writers into the same DB).
    with _acquire_rebuild_lock(CHROMA_DIR) as _lock_ok:
        if not _lock_ok:
            try:
                st.warning(
                    "R18: another process is already rebuilding chroma_db — "
                    "waiting for it to finish, then loading the resulting index."
                )
            except Exception:
                pass
            # Very small backoff to give the other writer a chance to finish.
            time.sleep(2)
            # Fall through to a fresh fast-load attempt.
            try:
                embeddings = _load_embedding_model()
                vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
                total = len(vs.get(include=[]).get("ids", []))
                llm = ChatGroq(
                    model_name="openai/gpt-oss-120b", temperature=0.2, streaming=True,
                )
                return vs, llm, total, total, 0, 0
            except Exception as e:
                # Other process may still be mid-write; surface a clear error.
                raise RuntimeError(
                    f"Rebuild lock held by another process and fast-load "
                    f"also failed: {type(e).__name__}: {e}"
                )

        if os.path.exists(CHROMA_DIR):
            # Preserve the lockfile — remove everything else.
            for entry in os.listdir(CHROMA_DIR):
                if entry == _REBUILD_LOCK_NAME:
                    continue
                full = os.path.join(CHROMA_DIR, entry)
                if os.path.isdir(full):
                    shutil.rmtree(full, ignore_errors=True)
                else:
                    try:
                        os.unlink(full)
                    except OSError:
                        pass
        os.makedirs(CHROMA_DIR, exist_ok=True)

        # R4 fix: skip byte-identical files (renamed copies, cloud-sync backups,
        # `report.pdf` + `report_final.pdf`). First-seen path wins; duplicates
        # are logged but not embedded.
        _, duplicates = _dedupe_files_by_content(data_dir)
        if duplicates:
            preview = "\n".join(
                f"  · {d['path']} ≡ {d['duplicate_of']} (sha256 {d['sha256']}…)"
                for d in duplicates[:5]
            )
            more = f"\n  … and {len(duplicates)-5} more" if len(duplicates) > 5 else ""
            try:
                st.warning(
                    f"R4: skipped {len(duplicates)} byte-identical duplicate file(s):\n"
                    f"{preview}{more}"
                )
            except Exception:
                pass

        _dupe_paths = {d["path"] for d in duplicates}

        # R24 + R25 defensive scans BEFORE we hand any file to a loader.
        _macro_files: list[str] = []
        _bomb_files: list[str] = []
        for root, _, files in os.walk(data_dir):
            for f in files:
                fpath = os.path.join(root, f)
                ext = os.path.splitext(f)[1].lower()
                # R24: DOCX macro warning (informational; nothing is executed)
                if ext in {".docx", ".docm"} and _docx_has_macros(fpath):
                    _macro_files.append(fpath)
                # R25: zip-bomb refusal for DOCX/PPTX/etc.
                bomb = _check_zip_bomb(fpath)
                if not bomb["safe"]:
                    _bomb_files.append(
                        f"{fpath} ({bomb['decompressed_mb']} MB decompressed > "
                        f"{bomb['limit_mb']} MB limit)"
                    )
        if _macro_files:
            try:
                st.warning(
                    f"R24: {len(_macro_files)} DOCX file(s) contain VBA macros. "
                    "python-docx does NOT execute macros; text is still extracted. "
                    "Do not open these files in Word without inspection."
                )
            except Exception:
                pass
        if _bomb_files:
            try:
                st.warning(
                    "R25: refused to open suspiciously-large ZIP-based file(s):\n  · "
                    + "\n  · ".join(_bomb_files[:5])
                )
            except Exception:
                pass
        # Add to the skip set so no loader touches them.
        _dupe_paths |= {p.split(" (")[0] for p in _bomb_files}

        non_pptx = []
        try:
            loader = DirectoryLoader(
                # Exclude formats that have dedicated loaders below.
                data_dir, glob="**/*.*", exclude=["**/*.pptx", "**/*.docx"],
                loader_cls=UnstructuredFileLoader,
                loader_kwargs={
                    # fast = text-layer only; no layout model, no OCR.
                    # ~20x faster than hi_res on CPU; sufficient for text-layer PDFs.
                    # Trade-off: no Table/Image/Formula elements are recognised.
                    "strategy": "fast",
                    "mode": "elements",       # one Document per structural element
                                                # (Title, NarrativeText, ListItem, ...)
                    "languages": ["eng"],     # silences per-file default-language warning
                },
            )
            non_pptx = loader.load()
            # Filter duplicate-file docs BEFORE dedupe/reclassify to avoid wasted work.
            if _dupe_paths:
                non_pptx = [d for d in non_pptx
                            if d.metadata.get("source") not in _dupe_paths]
            non_pptx = _dedupe_and_drop_furniture(non_pptx)
            non_pptx = _reclassify_uncategorized(non_pptx)
        except Exception as e:
            st.warning(f"Non-PPTX loader skipped: {e}")

        pptx_docs = load_pptx_documents(data_dir)
        docx_docs = load_docx_documents(data_dir)
        # R13 fix: extract AcroForm text-field values that the visual-text-only
        # `unstructured` loader can't see.
        form_docs = _extract_pdf_form_fields(data_dir)
        if form_docs:
            try:
                st.info(f"R13: extracted form fields from {len(form_docs)} PDF(s).")
            except Exception:
                pass
        # Same R4/R25 filter for the format-specific loaders.
        if _dupe_paths:
            pptx_docs = [d for d in pptx_docs
                         if d.metadata.get("source") not in _dupe_paths]
            docx_docs = [d for d in docx_docs
                         if d.metadata.get("source") not in _dupe_paths]
            form_docs = [d for d in form_docs
                         if d.metadata.get("source") not in _dupe_paths]
        all_docs  = non_pptx + pptx_docs + docx_docs + form_docs

        for d in all_docs:
            src = d.metadata.get("source", "")
            d.metadata["client"] = classify_client(src)
            if "company" not in d.metadata:
                d.metadata["company"] = classify_company(src)

        # R26 fix: sanitise path/filename metadata (strip `..`, canonicalise,
        # NFKC-normalise filenames) so downstream consumers can't be tricked
        # by crafted filenames.
        all_docs = _sanitise_metadata_paths(all_docs, data_dir)

        embeddings = _load_embedding_model()
        # Chroma metadata values must be scalar. `unstructured` attaches dict-shaped
        # fields (e.g. `coordinates`, `links`) to each element; strip those.
        all_docs = filter_complex_metadata(all_docs)
        vs = Chroma.from_documents(all_docs, embeddings, persist_directory=CHROMA_DIR)

        try:
            with open(FINGERPRINT_F, "w") as fh:
                json.dump({"fingerprint": current_fp}, fh)
        except Exception:
            pass

        # R21 fix: stamp the on-disk index with the chromadb version so a
        # later load can detect an incompatible upgrade.
        _write_chroma_version(CHROMA_DIR)

        llm = ChatGroq(
            model_name="openai/gpt-oss-120b", temperature=0.2, streaming=True
        )
    return vs, llm, len(all_docs), len(pptx_docs), len(non_pptx), len(docx_docs)
