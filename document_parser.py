import io
import re
from typing import Any

from docx import Document
from pypdf import PdfReader


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_chunks(text: str, chunk_size: int = 1800, overlap: int = 200) -> list[str]:
    text = _clean_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            break_point = max(
                text.rfind("\n\n", start + chunk_size // 2, end),
                text.rfind(". ", start + chunk_size // 2, end),
                text.rfind("\n", start + chunk_size // 2, end),
            )
            if break_point != -1:
                end = break_point + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def parse_and_chunk_file(
    filename: str,
    file_bytes: bytes,
    chunk_size: int = 1800,
    overlap: int = 200,
) -> list[dict[str, Any]]:
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    results: list[dict[str, Any]] = []

    if ext == "pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for chunk in _split_into_chunks(page_text, chunk_size, overlap):
                results.append(
                    {
                        "content": chunk,
                        "page_label": f"page:{page_num}",
                    }
                )

    elif ext == "docx":
        doc = Document(io.BytesIO(file_bytes))
        current_heading = ""
        buffer_paragraphs: list[str] = []
        part_counter = 1

        def flush_buffer():
            nonlocal part_counter
            combined = "\n".join(buffer_paragraphs).strip()
            if not combined:
                return
            label = f"heading:{current_heading}" if current_heading else f"part:{part_counter}"
            for chunk in _split_into_chunks(combined, chunk_size, overlap):
                results.append({"content": chunk, "page_label": label})
            part_counter += 1
            buffer_paragraphs.clear()

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or "başlık" in style_name or "kop" in style_name or "titre" in style_name:
                flush_buffer()
                current_heading = text[:80]
                buffer_paragraphs.append(text)
            else:
                buffer_paragraphs.append(text)

        for table in doc.tables:
            table_lines = []
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    table_lines.append(" | ".join(cells))
            if table_lines:
                buffer_paragraphs.append("\n".join(table_lines))

        flush_buffer()

    elif ext == "txt":
        try:
            raw_text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raw_text = file_bytes.decode("cp1254", errors="replace")

        chunks = _split_into_chunks(raw_text, chunk_size, overlap)
        for idx, chunk in enumerate(chunks, start=1):
            results.append({"content": chunk, "page_label": f"part:{idx}"})

    else:
        raise ValueError("Desteklenmeyen dosya türü. Lütfen PDF, DOCX veya TXT yükleyin.")

    if not results:
        raise ValueError(
            "Dosyadan okunabilir metin çıkarılamadı. "
            "(Eğer taranmış resim PDF ise metin seçilebilir olmalıdır.)"
        )

    for idx, item in enumerate(results):
        item["chunk_index"] = idx

    return results
