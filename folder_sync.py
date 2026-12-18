import hashlib
import os
import platform
import re
import subprocess
from typing import Any, Callable

import database as db
import document_parser as parser
import rag_engine as rag

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KAYNAKLAR_DIR = os.path.join(BASE_DIR, "kaynaklar")
SUPPORTED_EXTS = {".pdf", ".docx", ".txt"}
README_FILENAME = "BURAYA_DOSYA_ATIN.txt"


def _safe_folder_label(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:48] or "Bolum"


def ensure_section_folders() -> dict[int, str]:
    """kaynaklar/ klasorunu ve her bolum icin alt klasorleri otomatik olusturur."""
    os.makedirs(KAYNAKLAR_DIR, exist_ok=True)
    sections = db.get_all_sections()
    existing_dirs = [
        d for d in os.listdir(KAYNAKLAR_DIR)
        if os.path.isdir(os.path.join(KAYNAKLAR_DIR, d))
    ]

    folder_map: dict[int, str] = {}
    for sec in sections:
        sid = int(sec["id"])
        prefix = f"{sid} - "
        matched = next((d for d in existing_dirs if d.startswith(prefix)), None)
        if matched:
            folder_path = os.path.join(KAYNAKLAR_DIR, matched)
        else:
            folder_name = f"{sid} - {_safe_folder_label(sec['name_tr'])}"
            folder_path = os.path.join(KAYNAKLAR_DIR, folder_name)
            os.makedirs(folder_path, exist_ok=True)
        folder_map[sid] = folder_path

    readme_path = os.path.join(KAYNAKLAR_DIR, README_FILENAME)
    if not os.path.exists(readme_path):
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(
                "KLASORE AT - TOPLU TARA KULLANIMI\n"
                "=================================\n"
                "1. PDF, DOCX veya TXT kaynak dosyalarinizi ilgili bolum klasorunun icine kopyalayin\n"
                "   (Ornek: '1 - Ramazan', '4 - Okul Ortami').\n"
                "2. Ardindan asagidaki iki yoldan birini kullanin:\n"
                "   - Uygulamadaki Yonetim Paneli > Kaynak Yonetimi > 'Klasoru Tara ve Yukle' butonuna basin.\n"
                "   - VEYA cok sayida buyuk dosya varsa ana klasordeki 'TOPLU_TARA_WINDOWS.bat' dosyasina cift tiklayin.\n"
                "3. Daha once yuklenmis dosyalar otomatik atlanir. Internet veya Google 503 hatasi olursa\n"
                "   islenen parcalar kaybolmaz; tekrar taradiginizda kaldigi yerden devam eder.\n"
            )
    return folder_map


def open_kaynaklar_folder() -> bool:
    ensure_section_folders()
    try:
        sys_name = platform.system()
        if sys_name == "Windows":
            os.startfile(KAYNAKLAR_DIR)  # type: ignore[attr-defined]
        elif sys_name == "Darwin":
            subprocess.Popen(["open", KAYNAKLAR_DIR])
        else:
            subprocess.Popen(["xdg-open", KAYNAKLAR_DIR])
        return True
    except Exception:
        return False


def compute_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def detect_language_from_text(sample_text: str, filename: str = "") -> str:
    fname_lower = filename.lower()
    for code in ("tr", "nl", "fr", "en", "ar", "de"):
        if re.search(rf"(?:^|[_\-\s\.]){code}(?:[_\-\s\.]|$)", fname_lower):
            return code

    sample = (sample_text or "")[:3000]
    if not sample.strip():
        return "other"

    arabic_chars = len(re.findall(r"[\u0600-\u06FF]", sample))
    if arabic_chars > 25:
        return "ar"

    lower = sample.lower()
    words = re.findall(r"[a-zçğıöşüàâäéèêëîïôöùûüç]+", lower)
    word_set = set(words)

    scores = {
        "tr": len(re.findall(r"[ğşıİçöü]", sample)) * 2
        + sum(1 for w in ("ve", "bir", "için", "ile", "olarak", "bu", "öğrenci", "okul", "namaz", "oruç", "ramazan", "ayinda") if w in word_set) * 3,
        "nl": sum(1 for w in ("het", "een", "van", "voor", "niet", "zijn", "op", "met", "leerlingen", "school", "onderwijs", "vasten") if w in word_set) * 3,
        "fr": sum(1 for w in ("les", "des", "une", "pour", "dans", "avec", "est", "sont", "élèves", "école", "jeûne", "prière") if w in word_set) * 3,
        "en": sum(1 for w in ("the", "and", "for", "with", "that", "from", "this", "students", "school", "fasting", "prayer") if w in word_set) * 3,
        "de": sum(1 for w in ("der", "die", "das", "und", "für", "mit", "nicht", "schule", "schüler", "fasten") if w in word_set) * 3,
    }
    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    return best_lang if best_score >= 6 else "other"


def _resolve_section_id_for_relpath(
    rel_path: str,
    sections: list[dict[str, Any]],
    default_section_id: int | None,
) -> int | None:
    parts = rel_path.replace("\\", "/").split("/")
    if len(parts) >= 2:
        top_folder = parts[0].strip()
        m = re.match(r"^(\d+)\s*[-_ ]", top_folder)
        if m:
            cand_id = int(m.group(1))
            if any(int(s["id"]) == cand_id for s in sections):
                return cand_id
        top_low = top_folder.lower()
        for s in sections:
            for key in ("name_tr", "name_nl", "name_fr"):
                if s[key].strip().lower() == top_low:
                    return int(s["id"])
    if default_section_id is not None:
        return default_section_id
    return int(sections[0]["id"]) if sections else None


def scan_kaynaklar_folder(default_section_id: int | None = None) -> list[dict[str, Any]]:
    ensure_section_folders()
    sections = db.get_all_sections()
    sec_by_id = {int(s["id"]): s for s in sections}

    found_files: list[dict[str, Any]] = []
    for root, dirs, files in os.walk(KAYNAKLAR_DIR):
        dirs.sort()
        for fname in sorted(files):
            if fname == README_FILENAME or fname.startswith(".") or fname.startswith("~$"):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_EXTS:
                continue

            abs_path = os.path.join(root, fname)
            rel_path = os.path.relpath(abs_path, KAYNAKLAR_DIR)
            section_id = _resolve_section_id_for_relpath(rel_path, sections, default_section_id)
            if section_id is None:
                continue

            try:
                with open(abs_path, "rb") as f:
                    raw_bytes = f.read()
            except OSError:
                continue

            file_hash = compute_sha256(raw_bytes)
            existing = db.find_document_by_hash(file_hash, section_id)
            if not existing:
                by_name = db.find_document_by_name(fname, section_id)
                if by_name and not by_name.get("file_hash") and by_name.get("status") == "ready":
                    existing = by_name

            if existing:
                if existing.get("status") == "ready":
                    status = "ready"
                else:
                    status = "in_progress"
                done_chunks = int(existing.get("chunk_count") or 0)
                total_chunks = int(existing.get("total_chunks") or 0)
            else:
                status = "new"
                done_chunks = 0
                total_chunks = 0

            sec = sec_by_id[section_id]
            found_files.append(
                {
                    "abs_path": abs_path,
                    "rel_path": rel_path,
                    "filename": fname,
                    "size_kb": max(1, round(len(raw_bytes) / 1024)),
                    "file_hash": file_hash,
                    "section_id": section_id,
                    "section_name_tr": sec["name_tr"],
                    "section_name_nl": sec["name_nl"],
                    "section_name_fr": sec["name_fr"],
                    "status": status,
                    "done_chunks": done_chunks,
                    "total_chunks": total_chunks,
                }
            )
    return found_files


def ingest_file_resumable(
    filename: str,
    raw_bytes: bytes,
    section_id: int,
    language: str = "auto",
    source_path: str = "",
    progress_callback: Callable[[int, int, int | None], None] | None = None,
) -> dict[str, Any]:
    file_hash = compute_sha256(raw_bytes)

    existing = db.find_document_by_hash(file_hash, section_id)
    if existing and existing.get("status") == "ready":
        return {
            "status": "skipped",
            "filename": filename,
            "document_id": existing["id"],
            "total_chunks": existing["chunk_count"],
            "newly_embedded": 0,
            "language": existing["language"],
        }

    parsed_chunks = parser.parse_and_chunk_file(filename, raw_bytes)
    total_chunks = len(parsed_chunks)

    if not language or language == "auto":
        sample_text = "\n".join(c["content"] for c in parsed_chunks[:3])
        resolved_lang = detect_language_from_text(sample_text, filename)
    else:
        resolved_lang = language

    doc_id, saved_indices = db.create_or_resume_document(
        filename=filename,
        section_id=section_id,
        language=resolved_lang,
        file_hash=file_hash,
        total_chunks=total_chunks,
        source_path=source_path,
    )

    pending_chunks = [c for c in parsed_chunks if int(c["chunk_index"]) not in saved_indices]
    already_done = total_chunks - len(pending_chunks)

    if not pending_chunks:
        db.mark_document_ready(doc_id, total_chunks=total_chunks)
        return {
            "status": "completed",
            "filename": filename,
            "document_id": doc_id,
            "total_chunks": total_chunks,
            "newly_embedded": 0,
            "language": resolved_lang,
        }

    def on_batch_done(start_idx: int, end_idx: int, batch_vecs: list[list[float]]) -> None:
        batch_items = []
        for ch, vec in zip(pending_chunks[start_idx:end_idx], batch_vecs):
            batch_items.append(
                {
                    "content": ch["content"],
                    "page_label": ch["page_label"],
                    "chunk_index": ch["chunk_index"],
                    "embedding": vec,
                }
            )
        db.append_document_chunks(doc_id, section_id, batch_items)

    rag.embed_texts(
        [c["content"] for c in pending_chunks],
        task_type="RETRIEVAL_DOCUMENT",
        progress_callback=progress_callback,
        on_batch_done=on_batch_done,
        initial_done=already_done,
        overall_total=total_chunks,
    )

    db.mark_document_ready(doc_id, total_chunks=total_chunks)
    return {
        "status": "completed",
        "filename": filename,
        "document_id": doc_id,
        "total_chunks": total_chunks,
        "newly_embedded": len(pending_chunks),
        "resumed_from": already_done,
        "language": resolved_lang,
    }
