import json
import os
import re
import sqlite3
import unicodedata
from datetime import datetime
from typing import Any

import numpy as np

_SEARCH_STOPWORDS = {
    # TR
    "nedir", "nasil", "neden", "nicin", "kac", "kim", "nerede", "hangi", "ne", "mi", "mu", "mı", "mü",
    "ile", "veya", "icin", "olan", "olarak", "gibi", "daha", "cok", "bir", "bu", "su", "o", "ve", "da", "de",
    "hakkinda", "konusunda", "bilgi", "ver", "acikla", "anlat",
    # NL
    "wat", "wie", "waar", "wanneer", "waarom", "hoe", "welke", "welk", "een", "het", "van", "voor", "met",
    "zijn", "wordt", "worden", "kan", "kunnen", "mag", "mogen", "over", "naar", "uit", "bij", "aan", "ook",
    "maar", "niet", "geen", "dan", "als", "betekent", "uitleg",
    # FR
    "que", "qui", "quoi", "quel", "quelle", "quels", "quelles", "comment", "pourquoi", "quand", "est",
    "sont", "une", "des", "les", "pour", "avec", "dans", "sur", "par", "pas", "plus", "tout", "tous",
    "peut", "peuvent", "signifie", "definition", "expliquer",
}

# Cache signature filler words: ONLY articles & polite fillers.
# Intentionally preserves all question-intent words (what/when/why/how/who/where,
# wat/wanneer/waarom/hoe, ne/nasil/neden, que/quand/pourquoi/comment) so
# distinct intents like "Wat is Ramadan?" vs "Wanneer is Ramadan?" never collide.
_CACHE_FILLER_WORDS = {
    # TR
    "bir", "acaba", "lutfen", "kisaca", "bana", "bize", "hakkinda", "konusunda",
    # NL
    "de", "het", "een", "alstublieft", "aub", "eigenlijk", "precies", "kort", "graag",
    # FR
    "le", "la", "les", "l", "un", "une", "des", "du", "svp", "brièvement", "brievement", "exactement",
}


def _normalize_for_search(text: str) -> str:
    if not text:
        return ""
    # Handle Turkish dotted/dotless I cleanly before NFKD
    text = text.replace("İ", "i").replace("I", "ı").lower()
    text = text.replace("ı", "i")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text


def build_cache_signature(question: str) -> str:
    """Soru metnini tutarli onbellek eslesmesi icin normalize eder (soru niyetini korur)."""
    norm = _normalize_for_search(question)
    norm = norm.replace("'", " ").replace("’", " ").replace("-", " ")
    raw_words = re.findall(r"[a-z0-9]+", norm)
    kept = [w for w in raw_words if w not in _CACHE_FILLER_WORDS]
    if not kept:
        kept = raw_words
    return " ".join(kept).strip()


def _extract_query_tokens(query_text: str) -> list[str]:
    norm = _normalize_for_search(query_text)
    raw_tokens = re.findall(r"[a-z0-9]{2,}", norm)
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if len(tok) < 3 or tok in _SEARCH_STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tokens


def _compute_lexical_score(tokens: list[str], content: str, page_label: str = "") -> float:
    if not tokens:
        return 0.0
    norm_content = _normalize_for_search(content)
    norm_label = _normalize_for_search(page_label)
    matched = 0.0
    for tok in tokens:
        # Word-start match supports agglutinative suffixes (e.g., sure -> sureler, suresi)
        matches = re.findall(rf"\b{re.escape(tok)}", norm_content)
        if matches:
            # Diminishing return for multiple occurrences in the same chunk
            freq_bonus = min(len(matches), 3) / 3.0
            matched += 0.7 + 0.3 * freq_bonus
        elif tok in norm_content:
            matched += 0.35
        if tok in norm_label:
            matched += 0.25
    return min(matched / len(tokens), 1.0)


def clean_filename_to_title(filename: str) -> str:
    """Ham dosya adini okunakli bir eser basligina cevirir."""
    if not filename:
        return ""
    base = os.path.splitext(os.path.basename(filename))[0]
    cleaned = re.sub(r"[_\-]+", " ", base)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or filename


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DB_DIR, "app.db")


def get_connection() -> sqlite3.Connection:
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def _ensure_column(cur: sqlite3.Cursor, table: str, column: str, col_def: str) -> None:
    cols = {row["name"] for row in cur.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")


def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            icon TEXT DEFAULT '📘',
            name_tr TEXT NOT NULL,
            name_nl TEXT NOT NULL,
            name_fr TEXT NOT NULL,
            desc_tr TEXT DEFAULT '',
            desc_nl TEXT DEFAULT '',
            desc_fr TEXT DEFAULT '',
            sort_order INTEGER DEFAULT 0
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            section_id INTEGER NOT NULL,
            language TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            chunk_count INTEGER DEFAULT 0,
            file_hash TEXT DEFAULT '',
            source_path TEXT DEFAULT '',
            status TEXT DEFAULT 'ready',
            total_chunks INTEGER DEFAULT 0,
            display_title TEXT DEFAULT '',
            author_org TEXT DEFAULT '',
            pub_year TEXT DEFAULT '',
            source_type TEXT DEFAULT 'institution',
            source_url TEXT DEFAULT '',
            FOREIGN KEY (section_id) REFERENCES sections(id) ON DELETE CASCADE
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            section_id INTEGER NOT NULL,
            content TEXT NOT NULL,
            page_label TEXT NOT NULL,
            embedding BLOB NOT NULL,
            chunk_index INTEGER DEFAULT 0,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
            FOREIGN KEY (section_id) REFERENCES sections(id) ON DELETE CASCADE
        );
        """
    )

    # Eski veritabani surumleri icin guvenli kolon gecisi (veri kaybi olmaz)
    _ensure_column(cur, "documents", "file_hash", "TEXT DEFAULT ''")
    _ensure_column(cur, "documents", "source_path", "TEXT DEFAULT ''")
    _ensure_column(cur, "documents", "status", "TEXT DEFAULT 'ready'")
    _ensure_column(cur, "documents", "total_chunks", "INTEGER DEFAULT 0")
    _ensure_column(cur, "documents", "display_title", "TEXT DEFAULT ''")
    _ensure_column(cur, "documents", "author_org", "TEXT DEFAULT ''")
    _ensure_column(cur, "documents", "pub_year", "TEXT DEFAULT ''")
    _ensure_column(cur, "documents", "source_type", "TEXT DEFAULT 'institution'")
    _ensure_column(cur, "documents", "source_url", "TEXT DEFAULT ''")
    _ensure_column(cur, "chunks", "chunk_index", "INTEGER DEFAULT 0")

    cur.execute(
        "UPDATE documents SET total_chunks = chunk_count WHERE (total_chunks IS NULL OR total_chunks = 0) AND chunk_count > 0"
    )
    cur.execute("UPDATE documents SET status = 'ready' WHERE status IS NULL OR status = ''")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS faq_cards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            section_id INTEGER NOT NULL,
            title_tr TEXT NOT NULL,
            title_nl TEXT NOT NULL,
            title_fr TEXT NOT NULL,
            question_tr TEXT DEFAULT '',
            question_nl TEXT DEFAULT '',
            question_fr TEXT DEFAULT '',
            fixed_answer_tr TEXT DEFAULT '',
            fixed_answer_nl TEXT DEFAULT '',
            fixed_answer_fr TEXT DEFAULT '',
            cached_answer_tr TEXT DEFAULT '',
            cached_answer_nl TEXT DEFAULT '',
            cached_answer_fr TEXT DEFAULT '',
            cached_sources_tr TEXT DEFAULT '[]',
            cached_sources_nl TEXT DEFAULT '[]',
            cached_sources_fr TEXT DEFAULT '[]',
            fixed_sources_tr TEXT DEFAULT '[]',
            fixed_sources_nl TEXT DEFAULT '[]',
            fixed_sources_fr TEXT DEFAULT '[]',
            cached_academic_refs_tr TEXT DEFAULT '[]',
            cached_academic_refs_nl TEXT DEFAULT '[]',
            cached_academic_refs_fr TEXT DEFAULT '[]',
            fixed_academic_refs_tr TEXT DEFAULT '[]',
            fixed_academic_refs_nl TEXT DEFAULT '[]',
            fixed_academic_refs_fr TEXT DEFAULT '[]',
            FOREIGN KEY (section_id) REFERENCES sections(id) ON DELETE CASCADE
        );
        """
    )

    # Eski veritabanlari icin FAQ kaynakca kolon gecisi (veri kaybi olmaz)
    for _col in (
        "fixed_sources_tr",
        "fixed_sources_nl",
        "fixed_sources_fr",
        "cached_academic_refs_tr",
        "cached_academic_refs_nl",
        "cached_academic_refs_fr",
        "fixed_academic_refs_tr",
        "fixed_academic_refs_nl",
        "fixed_academic_refs_fr",
    ):
        _ensure_column(cur, "faq_cards", _col, "TEXT DEFAULT '[]'")

    # Tutarli serbest soru-cevap onbellegi
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS qa_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            normalized_question TEXT NOT NULL,
            original_question TEXT NOT NULL,
            lang TEXT NOT NULL,
            section_id INTEGER NOT NULL DEFAULT 0,
            answer_mode TEXT NOT NULL,
            archive_version INTEGER NOT NULL DEFAULT 1,
            answer TEXT NOT NULL,
            sources_json TEXT DEFAULT '[]',
            academic_refs_json TEXT DEFAULT '[]',
            evidence_level TEXT DEFAULT 'none',
            scope TEXT DEFAULT 'global',
            used_general_knowledge INTEGER DEFAULT 0,
            hit_count INTEGER DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    cur.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_qa_cache_lookup
        ON qa_cache (normalized_question, lang, section_id, answer_mode, archive_version);
        """
    )

    ver_row = cur.execute("SELECT value FROM settings WHERE key = 'archive_version'").fetchone()
    if not ver_row:
        cur.execute("INSERT INTO settings (key, value) VALUES ('archive_version', '1')")

    seeded = cur.execute("SELECT value FROM settings WHERE key = 'seeded'").fetchone()
    if not seeded:
        default_sections = [
            (
                "🌙",
                "Ramazan",
                "Ramadan",
                "Ramadan",
                "Oruç, sahur, iftar ve okul günlerinde pratik bilgiler.",
                "Vasten, suhoor, iftar en praktische info voor schooldagen.",
                "Jeûne, suhoor, iftar et informations pratiques à l'école.",
                1,
            ),
            (
                "📖",
                "Kuran",
                "Koran",
                "Coran",
                "Kur'an-ı Kerim hakkında temel bilgiler ve kavramlar.",
                "Basisinformatie over de Koran en belangrijke begrippen.",
                "Informations de base sur le Coran et concepts clés.",
                2,
            ),
            (
                "🕌",
                "Namaz",
                "Gebed (Salat)",
                "Prière (Salat)",
                "Beş vakit namaz, abdest ve Cuma namazı hakkında bilgiler.",
                "De vijf dagelijkse gebeden, rituele wassing en het vrijdaggebed.",
                "Les cinq prières quotidiennes, les ablutions et la prière du vendredi.",
                3,
            ),
            (
                "🏫",
                "Okul Ortamı",
                "Schoolomgeving",
                "Milieu scolaire",
                "Yemekhane, beden eğitimi, geziler ve bayram izinleri.",
                "Maaltijden, lichamelijke opvoeding, uitstappen en feestdagen.",
                "Repas, éducation physique, sorties scolaires et jours de fête.",
                4,
            ),
        ]

        section_ids = {}
        for item in default_sections:
            cur.execute(
                """
                INSERT INTO sections (icon, name_tr, name_nl, name_fr, desc_tr, desc_nl, desc_fr, sort_order)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                item,
            )
            section_ids[item[1]] = cur.lastrowid

        starter_cards = [
            (
                section_ids["Ramazan"],
                "Öğrenciler kaç yaşında oruç tutmaya başlar?",
                "Vanaf welke leeftijd vasten leerlingen?",
                "À partir de quel âge les élèves commencent-ils à jeûner ?",
                "İslam'da öğrenciler kaç yaşında oruç tutmaya başlar?",
                "Vanaf welke leeftijd zijn leerlingen verplicht om te vasten tijdens de ramadan?",
                "À partir de quel âge le jeûne du ramadan est-il obligatoire pour les élèves ?",
            ),
            (
                section_ids["Ramazan"],
                "Oruçlu öğrenci beden eğitimi dersine katılabilir mi?",
                "Mag een vastende leerling meedoen aan de les LO?",
                "Un élève qui jeûne peut-il participer au cours d'éducation physique ?",
                "Oruç tutan bir öğrenci okulda beden eğitimi veya spor dersine katılabilir mi?",
                "Kan een vastende leerling deelnemen aan de les lichamelijke opvoeding of sport?",
                "Un élève qui jeûne peut-il participer au cours d'éducation physique ou de sport ?",
            ),
            (
                section_ids["Okul Ortamı"],
                "Helal beslenme ve yemekhane kuralları nelerdir?",
                "Wat betekent halal eten op school?",
                "Que signifie manger halal à l'école ?",
                "Okul ortamında Müslüman öğrenciler için helal beslenme ve yasak gıdalar nelerdir?",
                "Wat zijn de regels rond halal voeding voor moslimleerlingen op school?",
                "Quelles sont les règles concernant l'alimentation halal pour les élèves musulmans à l'école ?",
            ),
        ]

        for card in starter_cards:
            cur.execute(
                """
                INSERT INTO faq_cards (section_id, title_tr, title_nl, title_fr, question_tr, question_nl, question_fr)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                card,
            )

        cur.execute("INSERT INTO settings (key, value) VALUES ('seeded', '1')")

    conn.commit()
    conn.close()


# ---------------- UYGULAMA AYARLARI VE ARŞİV SÜRÜMÜ ----------------

def get_setting(key: str, default: str = "") -> str:
    conn = get_connection()
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    conn.close()
    if row and row["value"] is not None:
        return str(row["value"])
    return default


def set_setting(key: str, value: str) -> None:
    conn = get_connection()
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, str(value)),
    )
    conn.commit()
    conn.close()


def get_archive_version() -> int:
    raw = get_setting("archive_version", "1")
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def bump_archive_version() -> int:
    """Yeni kaynak yuklendiginde, silindiginde veya kunyesi degistiginde arsiv surumunu artirir."""
    conn = get_connection()
    row = conn.execute("SELECT value FROM settings WHERE key = 'archive_version'").fetchone()
    try:
        curr = max(1, int(row["value"])) if row and row["value"] else 1
    except ValueError:
        curr = 1
    nxt = curr + 1
    conn.execute(
        "INSERT INTO settings (key, value) VALUES ('archive_version', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(nxt),),
    )
    conn.commit()
    conn.close()
    return nxt


# ---------------- BÖLÜM İŞLEMLERİ ----------------

def get_all_sections() -> list[dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT s.*,
               (SELECT COUNT(*) FROM documents d WHERE d.section_id = s.id) AS doc_count,
               (SELECT COUNT(*) FROM faq_cards f WHERE f.section_id = s.id) AS card_count
        FROM sections s
        ORDER BY s.sort_order ASC, s.id ASC
        """
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_section(section_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    row = conn.execute("SELECT * FROM sections WHERE id = ?", (section_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def create_section(
    icon: str,
    name_tr: str,
    name_nl: str,
    name_fr: str,
    desc_tr: str,
    desc_nl: str,
    desc_fr: str,
) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO sections (icon, name_tr, name_nl, name_fr, desc_tr, desc_nl, desc_fr)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (icon.strip() or "📘", name_tr.strip(), name_nl.strip(), name_fr.strip(), desc_tr.strip(), desc_nl.strip(), desc_fr.strip()),
    )
    section_id = cur.lastrowid
    conn.commit()
    conn.close()
    return section_id


def update_section(
    section_id: int,
    icon: str,
    name_tr: str,
    name_nl: str,
    name_fr: str,
    desc_tr: str,
    desc_nl: str,
    desc_fr: str,
) -> None:
    conn = get_connection()
    conn.execute(
        """
        UPDATE sections
        SET icon = ?, name_tr = ?, name_nl = ?, name_fr = ?, desc_tr = ?, desc_nl = ?, desc_fr = ?
        WHERE id = ?
        """,
        (icon.strip() or "📘", name_tr.strip(), name_nl.strip(), name_fr.strip(), desc_tr.strip(), desc_nl.strip(), desc_fr.strip(), section_id),
    )
    conn.commit()
    conn.close()


def delete_section(section_id: int) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM sections WHERE id = ?", (section_id,))
    conn.commit()
    conn.close()
    bump_archive_version()


# ---------------- KAYNAK VE VEKTÖR İŞLEMLERİ ----------------

def find_document_by_hash(file_hash: str, section_id: int) -> dict[str, Any] | None:
    if not file_hash:
        return None
    conn = get_connection()
    row = conn.execute(
        """
        SELECT * FROM documents
        WHERE file_hash = ? AND section_id = ?
        ORDER BY id DESC LIMIT 1
        """,
        (file_hash, section_id),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def find_document_by_name(filename: str, section_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    row = conn.execute(
        """
        SELECT * FROM documents
        WHERE filename = ? AND section_id = ?
        ORDER BY id DESC LIMIT 1
        """,
        (filename, section_id),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_existing_chunk_indices(document_id: int) -> set[int]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT chunk_index FROM chunks WHERE document_id = ?",
        (document_id,),
    ).fetchall()
    conn.close()
    return {int(r["chunk_index"]) for r in rows}


def create_or_resume_document(
    filename: str,
    section_id: int,
    language: str,
    file_hash: str,
    total_chunks: int,
    source_path: str = "",
) -> tuple[int, set[int]]:
    conn = get_connection()
    cur = conn.cursor()
    existing = cur.execute(
        """
        SELECT * FROM documents
        WHERE file_hash = ? AND section_id = ?
        ORDER BY id DESC LIMIT 1
        """,
        (file_hash, section_id),
    ).fetchone()

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    if existing:
        doc_id = int(existing["id"])
        cur.execute(
            """
            UPDATE documents
            SET filename = ?, language = ?, source_path = ?, total_chunks = ?, uploaded_at = ?
            WHERE id = ?
            """,
            (filename, language, source_path, total_chunks, now_str, doc_id),
        )
        rows = cur.execute("SELECT chunk_index FROM chunks WHERE document_id = ?", (doc_id,)).fetchall()
        saved_indices = {int(r["chunk_index"]) for r in rows}
        conn.commit()
        conn.close()
        return doc_id, saved_indices

    cur.execute(
        """
        INSERT INTO documents (
            filename, section_id, language, uploaded_at,
            chunk_count, file_hash, source_path, status, total_chunks
        )
        VALUES (?, ?, ?, ?, 0, ?, ?, 'in_progress', ?)
        """,
        (filename, section_id, language, now_str, file_hash, source_path, total_chunks),
    )
    doc_id = cur.lastrowid
    conn.commit()
    conn.close()
    return doc_id, set()


def append_document_chunks(
    document_id: int,
    section_id: int,
    chunks_with_embeddings: list[dict[str, Any]],
) -> int:
    conn = get_connection()
    cur = conn.cursor()
    rows_to_insert = []
    for item in chunks_with_embeddings:
        vec = np.array(item["embedding"], dtype=np.float32)
        rows_to_insert.append(
            (
                document_id,
                section_id,
                item["content"],
                item["page_label"],
                vec.tobytes(),
                int(item.get("chunk_index", 0)),
            )
        )

    cur.executemany(
        """
        INSERT INTO chunks (document_id, section_id, content, page_label, embedding, chunk_index)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )

    cnt_row = cur.execute(
        "SELECT COUNT(*) AS cnt FROM chunks WHERE document_id = ?",
        (document_id,),
    ).fetchone()
    new_count = int(cnt_row["cnt"]) if cnt_row else 0
    cur.execute(
        "UPDATE documents SET chunk_count = ? WHERE id = ?",
        (new_count, document_id),
    )
    conn.commit()
    conn.close()
    return new_count


def mark_document_ready(document_id: int, total_chunks: int | None = None) -> None:
    conn = get_connection()
    cur = conn.cursor()
    cnt_row = cur.execute(
        "SELECT COUNT(*) AS cnt FROM chunks WHERE document_id = ?",
        (document_id,),
    ).fetchone()
    actual_cnt = int(cnt_row["cnt"]) if cnt_row else 0
    final_total = total_chunks if total_chunks is not None else actual_cnt
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    cur.execute(
        """
        UPDATE documents
        SET status = 'ready', chunk_count = ?, total_chunks = ?, uploaded_at = ?
        WHERE id = ?
        """,
        (actual_cnt, final_total, now_str, document_id),
    )
    conn.commit()
    conn.close()
    bump_archive_version()


def add_document_with_chunks(
    filename: str,
    section_id: int,
    language: str,
    chunks_with_embeddings: list[dict[str, Any]],
    file_hash: str = "",
    source_path: str = "",
) -> int:
    conn = get_connection()
    cur = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    total = len(chunks_with_embeddings)

    cur.execute(
        """
        INSERT INTO documents (
            filename, section_id, language, uploaded_at,
            chunk_count, file_hash, source_path, status, total_chunks
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, 'ready', ?)
        """,
        (filename, section_id, language, now_str, total, file_hash, source_path, total),
    )
    doc_id = cur.lastrowid

    rows_to_insert = []
    for idx, item in enumerate(chunks_with_embeddings):
        vec = np.array(item["embedding"], dtype=np.float32)
        rows_to_insert.append(
            (doc_id, section_id, item["content"], item["page_label"], vec.tobytes(), idx)
        )

    cur.executemany(
        """
        INSERT INTO chunks (document_id, section_id, content, page_label, embedding, chunk_index)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )

    conn.commit()
    conn.close()
    bump_archive_version()
    return doc_id


def get_documents(section_id: int | None = None) -> list[dict[str, Any]]:
    conn = get_connection()
    if section_id is not None:
        rows = conn.execute(
            """
            SELECT d.*, s.name_tr AS section_name_tr, s.name_nl AS section_name_nl, s.name_fr AS section_name_fr
            FROM documents d
            JOIN sections s ON d.section_id = s.id
            WHERE d.section_id = ?
            ORDER BY d.id DESC
            """,
            (section_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT d.*, s.name_tr AS section_name_tr, s.name_nl AS section_name_nl, s.name_fr AS section_name_fr
            FROM documents d
            JOIN sections s ON d.section_id = s.id
            ORDER BY d.id DESC
            """
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_document_metadata(
    doc_id: int,
    display_title: str = "",
    author_org: str = "",
    pub_year: str = "",
    source_type: str = "institution",
    source_url: str = "",
) -> None:
    clean_url = (source_url or "").strip()
    if clean_url and not re.match(r"^https?://", clean_url, re.IGNORECASE):
        clean_url = "https://" + clean_url
    conn = get_connection()
    conn.execute(
        """
        UPDATE documents
        SET display_title = ?, author_org = ?, pub_year = ?, source_type = ?, source_url = ?
        WHERE id = ?
        """,
        (
            display_title.strip(),
            author_org.strip(),
            pub_year.strip(),
            source_type.strip() or "institution",
            clean_url,
            doc_id,
        ),
    )
    conn.commit()
    conn.close()
    bump_archive_version()


def delete_document(doc_id: int) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    conn.close()
    bump_archive_version()


def count_total_chunks() -> int:
    conn = get_connection()
    row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
    conn.close()
    return int(row["cnt"]) if row else 0


def search_similar_chunks(
    query_embedding: list[float],
    section_id: int | None = None,
    top_k: int = 12,
    query_text: str = "",
) -> list[dict[str, Any]]:
    conn = get_connection()
    if section_id is not None:
        rows = conn.execute(
            """
            SELECT c.id AS chunk_id, c.content, c.page_label, c.embedding, c.section_id,
                   d.filename, d.display_title, d.author_org, d.pub_year, d.source_type, d.source_url,
                   s.name_tr AS section_name_tr, s.name_nl AS section_name_nl, s.name_fr AS section_name_fr
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            JOIN sections s ON c.section_id = s.id
            WHERE c.section_id = ?
            """,
            (section_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT c.id AS chunk_id, c.content, c.page_label, c.embedding, c.section_id,
                   d.filename, d.display_title, d.author_org, d.pub_year, d.source_type, d.source_url,
                   s.name_tr AS section_name_tr, s.name_nl AS section_name_nl, s.name_fr AS section_name_fr
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            JOIN sections s ON c.section_id = s.id
            """
        ).fetchall()
    conn.close()

    if not rows:
        return []

    query_vec = np.array(query_embedding, dtype=np.float32)
    query_norm = np.linalg.norm(query_vec)
    if query_norm == 0:
        return []

    vectors = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    norms = np.linalg.norm(vectors, axis=1)
    norms = np.where(norms == 0, 1e-10, norms)
    vec_scores = (vectors @ query_vec) / (norms * query_norm)

    tokens = _extract_query_tokens(query_text) if query_text else []
    if tokens:
        lex_scores = np.array(
            [_compute_lexical_score(tokens, r["content"], r["page_label"]) for r in rows],
            dtype=np.float32,
        )
        # Hibrit skor: anlamsal benzerlik + anahtar kelime eslesme destegi
        scores = np.minimum(1.0, vec_scores + 0.22 * lex_scores)
    else:
        scores = vec_scores

    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        r = rows[int(idx)]
        results.append(
            {
                "chunk_id": r["chunk_id"],
                "content": r["content"],
                "page_label": r["page_label"],
                "section_id": r["section_id"],
                "filename": r["filename"],
                "display_title": r["display_title"] or "",
                "author_org": r["author_org"] or "",
                "pub_year": r["pub_year"] or "",
                "source_type": r["source_type"] or "institution",
                "source_url": r["source_url"] or "",
                "section_name_tr": r["section_name_tr"],
                "section_name_nl": r["section_name_nl"],
                "section_name_fr": r["section_name_fr"],
                "score": float(scores[int(idx)]),
                "vector_score": float(vec_scores[int(idx)]),
            }
        )
    return results


def search_chunks_lexical(
    query_text: str,
    section_id: int | None = None,
    top_k: int = 12,
    extra_keywords: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Embedding API kotasi doldugunda veya erisilemediginde 0 API kotasiyla yerel kelime aramasi yapar."""
    combined_query = query_text or ""
    if extra_keywords:
        combined_query = combined_query + " " + " ".join(extra_keywords)
    tokens = _extract_query_tokens(combined_query)
    if not tokens:
        return []

    conn = get_connection()
    if section_id is not None:
        rows = conn.execute(
            """
            SELECT c.id AS chunk_id, c.content, c.page_label, c.section_id,
                   d.filename, d.display_title, d.author_org, d.pub_year, d.source_type, d.source_url,
                   s.name_tr AS section_name_tr, s.name_nl AS section_name_nl, s.name_fr AS section_name_fr
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            JOIN sections s ON c.section_id = s.id
            WHERE c.section_id = ?
            """,
            (section_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT c.id AS chunk_id, c.content, c.page_label, c.section_id,
                   d.filename, d.display_title, d.author_org, d.pub_year, d.source_type, d.source_url,
                   s.name_tr AS section_name_tr, s.name_nl AS section_name_nl, s.name_fr AS section_name_fr
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            JOIN sections s ON c.section_id = s.id
            """
        ).fetchall()
    conn.close()

    if not rows:
        return []

    scored: list[tuple[float, Any]] = []
    for r in rows:
        lex_score = _compute_lexical_score(tokens, r["content"], r["page_label"])
        if lex_score > 0.0:
            scored.append((lex_score, r))

    if not scored:
        return []

    scored.sort(key=lambda item: item[0], reverse=True)
    results = []
    for score_val, r in scored[:top_k]:
        results.append(
            {
                "chunk_id": r["chunk_id"],
                "content": r["content"],
                "page_label": r["page_label"],
                "section_id": r["section_id"],
                "filename": r["filename"],
                "display_title": r["display_title"] or "",
                "author_org": r["author_org"] or "",
                "pub_year": r["pub_year"] or "",
                "source_type": r["source_type"] or "institution",
                "source_url": r["source_url"] or "",
                "section_name_tr": r["section_name_tr"],
                "section_name_nl": r["section_name_nl"],
                "section_name_fr": r["section_name_fr"],
                "score": float(score_val),
                "vector_score": 0.0,
            }
        )
    return results


# ---------------- TUTARLI SORU-CEVAP ÖNBELLEĞİ (QA CACHE) ----------------

def find_qa_cache(
    question: str,
    lang: str,
    section_id: int | None,
    answer_mode: str,
) -> dict[str, Any] | None:
    sig = build_cache_signature(question)
    if not sig:
        return None
    sec_key = int(section_id) if section_id is not None else 0
    arch_ver = get_archive_version()

    conn = get_connection()
    row = conn.execute(
        """
        SELECT * FROM qa_cache
        WHERE normalized_question = ?
          AND lang = ?
          AND section_id = ?
          AND answer_mode = ?
          AND archive_version = ?
        ORDER BY id DESC LIMIT 1
        """,
        (sig, lang, sec_key, answer_mode, arch_ver),
    ).fetchone()

    if row:
        conn.execute(
            "UPDATE qa_cache SET hit_count = hit_count + 1, updated_at = ? WHERE id = ?",
            (datetime.now().strftime("%Y-%m-%d %H:%M"), row["id"]),
        )
        conn.commit()
        data = dict(row)
        conn.close()
        return {
            "found": True,
            "language": data["lang"],
            "answer": data["answer"],
            "sources": json.loads(data["sources_json"] or "[]"),
            "academic_references": json.loads(data["academic_refs_json"] or "[]"),
            "evidence_level": data["evidence_level"] or "none",
            "scope": data["scope"] or "global",
            "answer_mode": data["answer_mode"],
            "used_general_knowledge": bool(data["used_general_knowledge"]),
            "from_qa_cache": True,
            "cache_id": data["id"],
        }

    conn.close()
    return None


def save_qa_cache(
    question: str,
    lang: str,
    section_id: int | None,
    answer_mode: str,
    result: dict[str, Any],
) -> None:
    if not result.get("found") or not (result.get("answer") or "").strip():
        return
    sig = build_cache_signature(question)
    if not sig:
        return
    sec_key = int(section_id) if section_id is not None else 0
    arch_ver = get_archive_version()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    sources_json = json.dumps(result.get("sources") or [], ensure_ascii=False)
    arefs_json = json.dumps(result.get("academic_references") or [], ensure_ascii=False)

    conn = get_connection()
    existing = conn.execute(
        """
        SELECT id FROM qa_cache
        WHERE normalized_question = ?
          AND lang = ?
          AND section_id = ?
          AND answer_mode = ?
          AND archive_version = ?
        ORDER BY id DESC LIMIT 1
        """,
        (sig, lang, sec_key, answer_mode, arch_ver),
    ).fetchone()

    if existing:
        conn.execute(
            """
            UPDATE qa_cache
            SET original_question = ?,
                answer = ?,
                sources_json = ?,
                academic_refs_json = ?,
                evidence_level = ?,
                scope = ?,
                used_general_knowledge = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                question.strip(),
                result["answer"].strip(),
                sources_json,
                arefs_json,
                result.get("evidence_level") or "none",
                result.get("scope") or "global",
                1 if result.get("used_general_knowledge") else 0,
                now_str,
                existing["id"],
            ),
        )
    else:
        conn.execute(
            """
            INSERT INTO qa_cache (
                normalized_question, original_question, lang, section_id,
                answer_mode, archive_version, answer, sources_json, academic_refs_json,
                evidence_level, scope, used_general_knowledge, hit_count, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                sig,
                question.strip(),
                lang,
                sec_key,
                answer_mode,
                arch_ver,
                result["answer"].strip(),
                sources_json,
                arefs_json,
                result.get("evidence_level") or "none",
                result.get("scope") or "global",
                1 if result.get("used_general_knowledge") else 0,
                now_str,
                now_str,
            ),
        )
    conn.commit()
    conn.close()


def get_qa_cache_entries(limit: int = 50, only_current_version: bool = True) -> list[dict[str, Any]]:
    conn = get_connection()
    if only_current_version:
        arch_ver = get_archive_version()
        rows = conn.execute(
            """
            SELECT * FROM qa_cache
            WHERE archive_version = ?
            ORDER BY hit_count DESC, updated_at DESC, id DESC
            LIMIT ?
            """,
            (arch_ver, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT * FROM qa_cache
            ORDER BY hit_count DESC, updated_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_qa_cache_entry(entry_id: int) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM qa_cache WHERE id = ?", (entry_id,))
    conn.commit()
    conn.close()


def clear_qa_cache() -> None:
    conn = get_connection()
    conn.execute("DELETE FROM qa_cache")
    conn.commit()
    conn.close()


# ---------------- SIK SORULAN KARTLAR (FAQ) ----------------

def get_faq_cards(section_id: int | None = None) -> list[dict[str, Any]]:
    conn = get_connection()
    if section_id is not None:
        rows = conn.execute(
            "SELECT * FROM faq_cards WHERE section_id = ? ORDER BY id ASC",
            (section_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT f.*, s.name_tr AS section_name_tr, s.name_nl AS section_name_nl, s.name_fr AS section_name_fr
            FROM faq_cards f
            JOIN sections s ON f.section_id = s.id
            ORDER BY f.section_id ASC, f.id ASC
            """
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_faq_card(card_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    row = conn.execute("SELECT * FROM faq_cards WHERE id = ?", (card_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def find_matching_approved_faq(
    question: str,
    lang: str,
    section_id: int | None = None,
) -> dict[str, Any] | None:
    """Kullanicinin sorusu onaylanmis bir FAQ kartiyla birebir eslesiyorsa o onayli cevabi dondurur."""
    if lang not in ("tr", "nl", "fr"):
        return None
    q_sig = build_cache_signature(question)
    if not q_sig:
        return None

    cards = get_faq_cards(section_id=section_id) if section_id is not None else get_faq_cards()
    if section_id is not None:
        # Once secili bolum, sonra diger bolumler
        all_cards = get_faq_cards()
        seen_ids = {c["id"] for c in cards}
        cards = cards + [c for c in all_cards if c["id"] not in seen_ids]

    for card in cards:
        fixed_ans = (card.get(f"fixed_answer_{lang}") or "").strip()
        if not fixed_ans:
            continue
        title_sig = build_cache_signature(card.get(f"title_{lang}") or "")
        quest_sig = build_cache_signature(card.get(f"question_{lang}") or "")
        if q_sig in (title_sig, quest_sig):
            try:
                fixed_sources = json.loads(card.get(f"fixed_sources_{lang}") or "[]")
            except Exception:
                fixed_sources = []
            try:
                fixed_arefs = json.loads(card.get(f"fixed_academic_refs_{lang}") or "[]")
            except Exception:
                fixed_arefs = []

            if fixed_sources and fixed_arefs:
                ev = "hybrid_verified"
            elif fixed_sources:
                ev = "archive_verified"
            elif fixed_arefs:
                ev = "academic_general"
            else:
                ev = "archive_verified"

            return {
                "found": True,
                "language": lang,
                "answer": fixed_ans,
                "sources": fixed_sources,
                "academic_references": fixed_arefs,
                "evidence_level": ev,
                "scope": "approved_faq",
                "answer_mode": "approved_faq",
                "used_general_knowledge": bool(fixed_arefs),
                "from_approved_faq": True,
                "faq_card_id": card["id"],
            }
    return None


def create_faq_card(
    section_id: int,
    title_tr: str,
    title_nl: str,
    title_fr: str,
    question_tr: str = "",
    question_nl: str = "",
    question_fr: str = "",
    fixed_answer_tr: str = "",
    fixed_answer_nl: str = "",
    fixed_answer_fr: str = "",
) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO faq_cards (
            section_id, title_tr, title_nl, title_fr,
            question_tr, question_nl, question_fr,
            fixed_answer_tr, fixed_answer_nl, fixed_answer_fr
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            section_id,
            title_tr.strip(),
            title_nl.strip(),
            title_fr.strip(),
            question_tr.strip() or title_tr.strip(),
            question_nl.strip() or title_nl.strip(),
            question_fr.strip() or title_fr.strip(),
            fixed_answer_tr.strip(),
            fixed_answer_nl.strip(),
            fixed_answer_fr.strip(),
        ),
    )
    card_id = cur.lastrowid
    conn.commit()
    conn.close()
    return card_id


def set_faq_fixed_citations(
    card_id: int,
    lang: str,
    sources: list[dict[str, Any]],
    academic_refs: list[dict[str, Any]],
) -> None:
    if lang not in ("tr", "nl", "fr"):
        return
    conn = get_connection()
    conn.execute(
        f"""
        UPDATE faq_cards
        SET fixed_sources_{lang} = ?,
            fixed_academic_refs_{lang} = ?
        WHERE id = ?
        """,
        (
            json.dumps(sources or [], ensure_ascii=False),
            json.dumps(academic_refs or [], ensure_ascii=False),
            card_id,
        ),
    )
    conn.commit()
    conn.close()


def promote_qa_cache_to_faq(entry_id: int, section_id: int) -> int | None:
    """Onbellekteki bir soru-cevabi kaynakcalariyla birlikte onayli FAQ kartina donusturur."""
    conn = get_connection()
    row = conn.execute("SELECT * FROM qa_cache WHERE id = ?", (entry_id,)).fetchone()
    conn.close()
    if not row:
        return None
    entry = dict(row)
    lang = entry["lang"] if entry["lang"] in ("tr", "nl", "fr") else "nl"
    q_text = entry["original_question"].strip()
    ans_text = entry["answer"].strip()

    kwargs = {
        "title_tr": q_text,
        "title_nl": q_text,
        "title_fr": q_text,
        "question_tr": q_text,
        "question_nl": q_text,
        "question_fr": q_text,
        "fixed_answer_tr": ans_text if lang == "tr" else "",
        "fixed_answer_nl": ans_text if lang == "nl" else "",
        "fixed_answer_fr": ans_text if lang == "fr" else "",
    }
    card_id = create_faq_card(section_id=section_id, **kwargs)
    try:
        srcs = json.loads(entry.get("sources_json") or "[]")
    except Exception:
        srcs = []
    try:
        arefs = json.loads(entry.get("academic_refs_json") or "[]")
    except Exception:
        arefs = []
    set_faq_fixed_citations(card_id, lang, srcs, arefs)
    return card_id


def update_faq_card(
    card_id: int,
    section_id: int,
    title_tr: str,
    title_nl: str,
    title_fr: str,
    question_tr: str,
    question_nl: str,
    question_fr: str,
    fixed_answer_tr: str,
    fixed_answer_nl: str,
    fixed_answer_fr: str,
) -> None:
    conn = get_connection()
    conn.execute(
        """
        UPDATE faq_cards
        SET section_id = ?,
            title_tr = ?, title_nl = ?, title_fr = ?,
            question_tr = ?, question_nl = ?, question_fr = ?,
            fixed_answer_tr = ?, fixed_answer_nl = ?, fixed_answer_fr = ?
        WHERE id = ?
        """,
        (
            section_id,
            title_tr.strip(),
            title_nl.strip(),
            title_fr.strip(),
            question_tr.strip() or title_tr.strip(),
            question_nl.strip() or title_nl.strip(),
            question_fr.strip() or title_fr.strip(),
            fixed_answer_tr.strip(),
            fixed_answer_nl.strip(),
            fixed_answer_fr.strip(),
            card_id,
        ),
    )
    conn.commit()
    conn.close()


def save_faq_cache(
    card_id: int,
    lang: str,
    answer: str,
    sources: list[dict[str, Any]],
    academic_refs: list[dict[str, Any]] | None = None,
) -> None:
    if lang not in ("tr", "nl", "fr"):
        return
    conn = get_connection()
    conn.execute(
        f"""
        UPDATE faq_cards
        SET cached_answer_{lang} = ?,
            cached_sources_{lang} = ?,
            cached_academic_refs_{lang} = ?
        WHERE id = ?
        """,
        (
            answer.strip(),
            json.dumps(sources or [], ensure_ascii=False),
            json.dumps(academic_refs or [], ensure_ascii=False),
            card_id,
        ),
    )
    conn.commit()
    conn.close()


def approve_faq_cache(card_id: int, lang: str) -> None:
    if lang not in ("tr", "nl", "fr"):
        return
    conn = get_connection()
    row = conn.execute(
        f"""
        SELECT cached_answer_{lang} AS ans,
               cached_sources_{lang} AS srcs,
               cached_academic_refs_{lang} AS arefs
        FROM faq_cards
        WHERE id = ?
        """,
        (card_id,),
    ).fetchone()
    if row and row["ans"]:
        conn.execute(
            f"""
            UPDATE faq_cards
            SET fixed_answer_{lang} = ?,
                fixed_sources_{lang} = ?,
                fixed_academic_refs_{lang} = ?,
                cached_answer_{lang} = '',
                cached_sources_{lang} = '[]',
                cached_academic_refs_{lang} = '[]'
            WHERE id = ?
            """,
            (row["ans"], row["srcs"] or "[]", row["arefs"] or "[]", card_id),
        )
    conn.commit()
    conn.close()


def clear_faq_cache(card_id: int | None = None) -> None:
    conn = get_connection()
    if card_id is not None:
        conn.execute(
            """
            UPDATE faq_cards
            SET cached_answer_tr = '', cached_answer_nl = '', cached_answer_fr = '',
                cached_sources_tr = '[]', cached_sources_nl = '[]', cached_sources_fr = '[]',
                cached_academic_refs_tr = '[]', cached_academic_refs_nl = '[]', cached_academic_refs_fr = '[]'
            WHERE id = ?
            """,
            (card_id,),
        )
    else:
        conn.execute(
            """
            UPDATE faq_cards
            SET cached_answer_tr = '', cached_answer_nl = '', cached_answer_fr = '',
                cached_sources_tr = '[]', cached_sources_nl = '[]', cached_sources_fr = '[]',
                cached_academic_refs_tr = '[]', cached_academic_refs_nl = '[]', cached_academic_refs_fr = '[]'
            """
        )
    conn.commit()
    conn.close()


def delete_faq_card(card_id: int) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM faq_cards WHERE id = ?", (card_id,))
    conn.commit()
    conn.close()


def checkpoint_wal() -> None:
    """WAL gunlugunu ana app.db dosyasina birlestirir (buluta yuklemeden once guvenli kayit)."""
    conn = get_connection()
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.commit()
    finally:
        conn.close()


def export_clean_db_bytes() -> bytes:
    """Tum verilerin tek bir app.db dosyasinda toplandigi temiz kopyayi dondurur."""
    checkpoint_wal()
    with open(DB_PATH, "rb") as f:
        return f.read()
