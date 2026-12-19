import math
import os
import re
import time
from typing import Any, Callable

from google import genai
from google.genai import types
from pydantic import BaseModel

import database as db
from translations import t

EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_GENERATION_MODEL = "gemini-3.5-flash-lite"
GENERATION_MODEL = DEFAULT_GENERATION_MODEL
FALLBACK_GENERATION_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]
EMBEDDING_DIM = 768
MIN_SIMILARITY = 0.26
RETRIEVAL_TOP_K = 12

ANSWER_MODE_STRICT = "strict_sources"
ANSWER_MODE_ENRICHED = "academic_enriched"
VALID_ANSWER_MODES = (ANSWER_MODE_ENRICHED, ANSWER_MODE_STRICT)
DEFAULT_ANSWER_MODE = ANSWER_MODE_ENRICHED

FREE_TIER_SAFE_PER_MINUTE = 90
EMBED_BATCH_SIZE = 20

_ACTIVE_GENERATION_MODEL: str | None = None
_QUERY_EMBED_CACHE: dict[str, list[float]] = {}
_QUERY_EMBED_CACHE_MAX = 256


class RagAnswerSchema(BaseModel):
    found: bool
    detected_language: str
    answer: str
    used_chunk_ids: list[int]
    used_general_knowledge: bool = False


def _normalize_model_name(name: str) -> str:
    clean = (name or "").strip()
    if clean.startswith("models/"):
        clean = clean[len("models/") :]
    return clean


def get_generation_model() -> str:
    env_model = _normalize_model_name(os.getenv("GEMINI_MODEL", ""))
    if env_model:
        return env_model
    if _ACTIVE_GENERATION_MODEL:
        return _ACTIVE_GENERATION_MODEL
    return DEFAULT_GENERATION_MODEL


def get_answer_mode() -> str:
    env_mode = os.getenv("ANSWER_MODE", "").strip().lower()
    if env_mode in VALID_ANSWER_MODES:
        return env_mode
    try:
        db_mode = db.get_setting("answer_mode", "").strip().lower()
        if db_mode in VALID_ANSWER_MODES:
            return db_mode
    except Exception:
        pass
    return DEFAULT_ANSWER_MODE


def is_api_key_configured() -> bool:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key) and key != "BURAYA_GEMINI_API_ANAHTARINIZI_YAZIN"


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY tanımlı değil.")
    return genai.Client(api_key=api_key)


def _extract_retry_seconds(error_text: str, default_sec: int = 62) -> int:
    match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", error_text, re.IGNORECASE)
    if match:
        return max(5, math.ceil(float(match.group(1))) + 3)
    match2 = re.search(r"retryDelay['\"]?:\s*['\"]?([0-9]+)s", error_text, re.IGNORECASE)
    if match2:
        return max(5, int(match2.group(1)) + 3)
    return default_sec


def _is_transient_server_error(err_str: str) -> bool:
    upper = err_str.upper()
    return any(
        token in upper
        for token in (
            "503",
            "UNAVAILABLE",
            "500",
            "INTERNAL",
            "504",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
            "TIMED OUT",
            "OVERLOADED",
            "CONNECTION",
            "REMOTEPROTOCOLERROR",
        )
    )


def _is_model_not_found_error(err_str: str) -> bool:
    upper = err_str.upper()
    return ("404" in upper or "NOT_FOUND" in upper) and any(
        token in upper for token in ("MODEL", "NO LONGER AVAILABLE", "NOT FOUND")
    )


def _extract_recommended_model(err_str: str) -> str | None:
    match = re.search(r"use\s+models/([a-zA-Z0-9._-]+)", err_str, re.IGNORECASE)
    if match:
        return _normalize_model_name(match.group(1))
    return None


def _discover_available_flash_models(client: genai.Client) -> list[str]:
    discovered: list[str] = []
    excluded = ("embedding", "imagen", "veo", "tts", "audio", "aqa", "robotics", "computer-use", "learnlm", "gemma")
    try:
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            name = _normalize_model_name(raw_name)
            lower = name.lower()
            if not lower.startswith("gemini"):
                continue
            if any(tok in lower for tok in excluded):
                continue
            actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if actions and not any("generatecontent" in str(a).lower() for a in actions):
                continue
            discovered.append(name)
    except Exception:
        return []

    def _rank(model_name: str) -> tuple[int, str]:
        low = model_name.lower()
        if "flash-lite" in low:
            tier = 0
        elif "flash" in low:
            tier = 1
        else:
            tier = 2
        return (tier, model_name)

    discovered.sort(reverse=True)
    discovered.sort(key=lambda x: _rank(x)[0])
    return discovered


def _sleep_with_callback(
    wait_seconds: int,
    done: int,
    total: int,
    progress_callback: Callable[[int, int, int | None], None] | None,
) -> None:
    for remaining in range(wait_seconds, 0, -1):
        if progress_callback:
            progress_callback(done, total, remaining)
        time.sleep(1)


def _generate_content_with_retry(
    client: genai.Client,
    model: str,
    contents: Any,
    config: types.GenerateContentConfig,
    max_retries: int = 5,
):
    global _ACTIVE_GENERATION_MODEL

    candidates: list[str] = []
    for candidate in [_normalize_model_name(model), get_generation_model(), *FALLBACK_GENERATION_MODELS]:
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    tried: set[str] = set()
    discovered_done = False
    last_exc: Exception | None = None

    idx = 0
    while idx < len(candidates):
        current_model = candidates[idx]
        idx += 1
        if current_model in tried:
            continue
        tried.add(current_model)

        for attempt in range(max_retries):
            try:
                resp = client.models.generate_content(
                    model=current_model,
                    contents=contents,
                    config=config,
                )
                _ACTIVE_GENERATION_MODEL = current_model
                return resp
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)

                if _is_model_not_found_error(err_str):
                    recommended = _extract_recommended_model(err_str)
                    if recommended and recommended not in tried and recommended not in candidates[idx:]:
                        candidates.insert(idx, recommended)
                    if idx >= len(candidates) and not discovered_done:
                        discovered_done = True
                        for found_model in _discover_available_flash_models(client):
                            if found_model not in tried and found_model not in candidates:
                                candidates.append(found_model)
                    break

                is_rate_limit = ("429" in err_str) or ("RESOURCE_EXHAUSTED" in err_str)
                is_daily_limit = ("PerDay" in err_str) or ("daily" in err_str.lower())
                is_transient = _is_transient_server_error(err_str)

                if attempt < max_retries - 1:
                    if is_rate_limit and not is_daily_limit:
                        wait_sec = min(_extract_retry_seconds(err_str, default_sec=20), 65)
                        time.sleep(wait_sec)
                        continue
                    if is_transient:
                        wait_sec = min(8 * (attempt + 1), 40)
                        time.sleep(wait_sec)
                        continue

                if is_transient:
                    raise RuntimeError(
                        "Google Gemini sunucuları şu anda geçici olarak yoğun (503 UNAVAILABLE). "
                        "Lütfen 1-2 dakika bekleyip tekrar deneyin."
                    ) from exc
                raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Uygun bir Gemini modeli bulunamadı.")


def embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    progress_callback: Callable[[int, int, int | None], None] | None = None,
    on_batch_done: Callable[[int, int, list[list[float]]], None] | None = None,
    initial_done: int = 0,
    overall_total: int | None = None,
) -> list[list[float]]:
    client = _get_client()
    all_embeddings: list[list[float]] = []
    total = len(texts)
    display_total = overall_total if overall_total is not None else total
    sent_in_window = 0
    window_start = time.monotonic()

    i = 0
    while i < total:
        batch = texts[i : i + EMBED_BATCH_SIZE]
        done_now = initial_done + len(all_embeddings)

        if sent_in_window > 0 and (sent_in_window + len(batch)) > FREE_TIER_SAFE_PER_MINUTE:
            elapsed = time.monotonic() - window_start
            wait_sec = max(1, math.ceil(62 - elapsed))
            if wait_sec > 0 and elapsed < 62:
                _sleep_with_callback(wait_sec, done_now, display_total, progress_callback)
            sent_in_window = 0
            window_start = time.monotonic()

        if progress_callback:
            progress_callback(done_now, display_total, None)

        is_query_task = (task_type == "RETRIEVAL_QUERY")
        max_retries = 2 if is_query_task else 8
        for attempt in range(max_retries):
            try:
                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=EMBEDDING_DIM,
                    ),
                )
                batch_vecs = [list(emb.values) for emb in response.embeddings]
                all_embeddings.extend(batch_vecs)
                sent_in_window += len(batch)

                if on_batch_done:
                    on_batch_done(i, i + len(batch), batch_vecs)

                if progress_callback:
                    progress_callback(initial_done + len(all_embeddings), display_total, None)
                break
            except Exception as exc:
                err_str = str(exc)
                is_rate_limit = ("429" in err_str) or ("RESOURCE_EXHAUSTED" in err_str)
                is_daily_limit = ("PerDay" in err_str) or ("daily" in err_str.lower())
                is_transient = _is_transient_server_error(err_str)

                if is_rate_limit and not is_daily_limit and attempt < max_retries - 1:
                    if is_query_task:
                        break  # Canli soruda kullaniciyi 1 dk bekletmek yerine yerel aramaya gec
                    wait_sec = _extract_retry_seconds(err_str, default_sec=62)
                    _sleep_with_callback(wait_sec, initial_done + len(all_embeddings), display_total, progress_callback)
                    sent_in_window = 0
                    window_start = time.monotonic()
                    continue

                if is_transient and attempt < max_retries - 1:
                    wait_sec = 2 if is_query_task else min(10 * (attempt + 1), 60)
                    _sleep_with_callback(wait_sec, initial_done + len(all_embeddings), display_total, progress_callback)
                    continue

                if is_daily_limit:
                    raise RuntimeError(
                        "Google Gemini ücretsiz günlük embedding kotanız doldu. "
                        "Şu ana kadar işlenen parçalar kaydedildi; yarın tekrar taradığınızda kaldığı yerden devam eder."
                    ) from exc

                if is_transient:
                    raise RuntimeError(
                        "Google Gemini sunucuları şu anda geçici olarak yoğun (503 UNAVAILABLE). "
                        "Şu ana kadar işlenen parçalar kaydedildi; birkaç dakika sonra tekrar taradığınızda kaldığı yerden devam eder."
                    ) from exc
                raise

        i += EMBED_BATCH_SIZE

    return all_embeddings


def _detect_question_language(question: str, fallback_lang: str) -> str:
    try:
        client = _get_client()
        resp = _generate_content_with_retry(
            client=client,
            model=get_generation_model(),
            contents=(
                "Detect the language of the following text. "
                "Reply with ONLY one two-letter code: 'tr' for Turkish, 'nl' for Dutch, or 'fr' for French. "
                f"If unclear, reply '{fallback_lang}'.\n\nText: {question}"
            ),
            config=types.GenerateContentConfig(temperature=0.0),
            max_retries=3,
        )
        code = (resp.text or "").strip().lower()[:2]
        return code if code in ("tr", "nl", "fr") else fallback_lang
    except Exception:
        return fallback_lang


def _build_strict_instruction(fallback_lang: str) -> str:
    return f"""
Sen Belçika'nın Flaman bölgesindeki okullarda çalışan öğretmenler için hazırlanmış, kurumsal, tarafsız ve pedagojik bir İslam bilgi rehberi asistanısın.

MOD: SIKI KAYNAK MODU (YALNIZCA YÜKLÜ KAYNAKLARDAN PROFESYONEL SENTEZ)

KESİN KURALLAR:
1. YALNIZCA KAYNAKLARA DAYAN: Cevabını SADECE aşağıda verilen kaynak parçalarına dayanarak yaz. Dışarıdan yeni bilgi, örnek, istatistik, kişisel görüş veya fetva niteliğinde yorum ASLA ekleme. `used_general_knowledge` alanını her zaman `false` yap.
2. BİLGİ YOKSA UYDURMA: Verilen kaynak parçaları soruyu yanıtlamaya yetmiyorsa `found` alanını `false`, `used_chunk_ids` listesini boş ve `answer` alanını boş bırak.
3. PROFESYONEL REHBER ÜSLUBU VE YAPISI: Kaynak cümlelerini kuru biçimde 1-2 cümleyle kopyalayıp bırakma; soruyu ilgilendiren TÜM kaynak parçalarındaki bilgileri akıcı ve kurumsal bir eğitim rehberi üslubunda birleştir:
   - İlk 1-2 cümlede sorunun doğrudan cevabını veya temel kavramın net tanımını ver (ana kavramı **kalın** vurgula).
   - Kaynaklarda birden fazla yön, kural, örnek veya mezhep bilgisi varsa bunları net **madde işaretleriyle** (`* **Başlık:** ...`) düzenle.
   - Teknik dini kavramlar geçiyorsa kaynakta yer alan açıklamayı sadeleştirerek anlaşılır kıl.
4. DİL KURALI: Kullanıcının sorusunun dilini tespit et (`tr`, `nl` veya `fr`; emin değilsen `{fallback_lang}` kullan). Cevabın tamamını sorunun dilinde doğal, akıcı ve profesyonel bir eğitim diliyle yaz. Felemenkçe cevaplarda Flaman okul terminolojisini kullan (`secundair onderwijs`, `leerlingen`, `lichamelijke opvoeding / LO`, `schoolreglement`).
5. AYET VE HADİS KURALI (ÇOK ÖNEMLİ): Kaynakta geçen Kur'an ayeti veya hadis metinlerini ASLA başka bir dile çevirme. Kaynakta hangi dilde ve nasıl yazıyorsa tırnak içinde aynen aktar; hemen yanına veya altına cevap dilinde kısa, sade bir açıklama ekle.
6. MEZHEP VE TARAFSIZLIK: Kaynak metinde farklı mezhep görüşleri (Hanefi, Maliki, Şafii, Hanbeli vb.) geçiyorsa bunları tarafsızca aktar.
7. KAYNAK İŞARETLEME: Cevabı oluştururken gerçekten yararlandığın tüm parçaların numaralarını `used_chunk_ids` listesine ekle.
""".strip()


def _build_enriched_instruction(fallback_lang: str) -> str:
    return f"""
Sen Avrupa ortaokul ve lise eğitimi (özellikle Belçika ve Flaman bölgesi - secundair onderwijs) ile akademik İslam ilahiyatı alanında uzman, öğretmenler için hazırlanmış profesyonel bir İslam bilgi rehberi asistanısın.

MOD: KAYNAK ÖNCELİKLİ + AKADEMİK İLAHİYAT ÇERÇEVESİ

TEMEL KURALLAR:
1. KAYNAK ÖNCELİĞİ: Öncelikle aşağıda verilen yüklü kaynak parçalarını esas al, onlardaki bilgileri eksiksiz ve doğru biçimde kullan, kaynaklarla asla çelişme ve yararlandığın tüm parçaların numaralarını `used_chunk_ids` listesine ekle.
2. AKADEMİK ZENGİNLEŞTİRME: Yüklü kaynaklarda sorulan kavram yalnızca 1-2 cümleyle geçiyorsa veya doğrudan eşleşen kayıt yoksa, genel kabul görmüş klasik ve güncel akademik İslam ilahiyatı ile Avrupa okul pedagojisi çerçevesinde cevabı profesyonelce detaylandır ve `used_general_knowledge` alanını `true` yap. Eğer cevabın tamamı zaten yüklü kaynaklardan geliyorsa `used_general_knowledge` alanını `false` yap.
3. KAPSAM DIŞI SORULAR: Soru İslam, Müslüman öğrenciler, din bilgisi veya okul hayatıyla tamamen ilgisizse `found` alanını `false` yap.
4. PROFESYONEL CEVAP YAPISI (ÖĞRETMEN REHBERİ STANDARDI):
   - Kuru, tek-iki cümlelik sözlük cevabı VERME; öğretmenin 25-30 saniyede okuyup konuyu bütünüyle kavrayabileceği kurumsal bir rehber metni yaz (ortalama 120-220 kelime).
   - **Açılış:** İlk 1-2 cümlede kavramın/sorunun net, anlaşılır tanımını ve doğrudan cevabını ver (temel terimi **kalın** vurgula; gerekirse kısa köken/anlam notu ekle).
   - **Temel Noktalar (2-4 Madde):** Yapı, kapsam, somut örnekler (ör. bir Kur'an kavramıysa somut örnekler, bir ibadetse temel ilkeler) ve teknik terimlerin sade açıklamalarını (`* **Başlık:** ...`) maddeler halinde sun.
   - **Mezhep ve Din-Kültür Ayrımı:** Okul pratiğini etkileyen durumlarda dini esaslar ile kültürel alışkanlıkları ayır; farklı mezhep gelenekleri (ör. Belçika'da yaygın olan Hanefi ve Maliki yaklaşımları) varsa birini diğerine üstün tutmadan kısaca belirt. Fetva dili kullanma.
   - **Okul / Sınıf Bağlamı:** Öğretmen, öğrenci veya veli iletişimi açısından pratik bir karşılığı varsa son maddede kısa ve kapsayıcı bir okul bağlamı notu ekle (TR: **Okul Bağlamında:**, NL: **In de schoolcontext:**, FR: **En contexte scolaire :**).
5. DİL KURALI: Kullanıcının sorusunun dilini tespit et (`tr`, `nl` veya `fr`; emin değilsen `{fallback_lang}` kullan). Cevabın tamamını kesinlikle sorunun dilinde doğal ve profesyonel bir üslupla yaz. Felemenkçe için Flaman okul terminolojisini tercih et (`secundair onderwijs`, `leerlingen`, `lichamelijke opvoeding / LO`, `schoolreglement`, `middagpauze`).
6. AYET VE HADİS KURALI (ÇOK ÖNEMLİ): Kaynakta geçen Kur'an ayeti veya hadis metinlerini ASLA başka bir dile çevirme. Kaynakta hangi dilde ve nasıl yazıyorsa kelimesi kelimesine tırnak içinde aynen aktar; hemen yanına veya altına cevap dilinde kısa, sade bir açıklama ekle.
""".strip()


def _generate_from_chunks(
    question: str,
    chunks: list[dict[str, Any]],
    fallback_lang: str,
    mode: str | None = None,
) -> dict[str, Any]:
    client = _get_client()
    active_mode = mode if mode in VALID_ANSWER_MODES else get_answer_mode()

    context_blocks = []
    chunk_map: dict[int, dict[str, Any]] = {}
    for ch in chunks:
        cid = int(ch["chunk_id"])
        chunk_map[cid] = ch
        context_blocks.append(
            f"[PARÇA_ID: {cid} | Dosya: {ch['filename']} | Konum: {ch['page_label']}]\n{ch['content']}"
        )

    if context_blocks:
        context_text = "\n\n---\n\n".join(context_blocks)
    else:
        context_text = "(Bu soru için yüklü kaynaklarda doğrudan eşleşen bir parça bulunmadı.)"

    if active_mode == ANSWER_MODE_STRICT:
        system_instruction = _build_strict_instruction(fallback_lang)
        temperature = 0.15
    else:
        system_instruction = _build_enriched_instruction(fallback_lang)
        temperature = 0.25

    user_prompt = f"""
KULLANICI SORUSU:
{question}

YÜKLENEN KAYNAK PARÇALARI:
{context_text}
""".strip()

    response = _generate_content_with_retry(
        client=client,
        model=get_generation_model(),
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=RagAnswerSchema,
        ),
    )

    parsed = RagAnswerSchema.model_validate_json(response.text)
    lang = parsed.detected_language.strip().lower()[:2]
    if lang not in ("tr", "nl", "fr"):
        lang = fallback_lang

    if not parsed.found or not parsed.answer.strip():
        return {
            "found": False,
            "language": lang,
            "answer": t("not_found", lang),
            "sources": [],
            "answer_mode": active_mode,
            "used_general_knowledge": False,
        }

    seen = set()
    sources = []
    if parsed.used_chunk_ids:
        ids_to_use = parsed.used_chunk_ids
    elif active_mode == ANSWER_MODE_STRICT and chunks:
        ids_to_use = [c["chunk_id"] for c in chunks[:2]]
    else:
        ids_to_use = []

    for cid in ids_to_use:
        ch = chunk_map.get(cid)
        if not ch:
            continue
        key = (ch["filename"], ch["page_label"])
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "filename": ch["filename"],
                    "page_label": ch["page_label"],
                    "section_name_tr": ch["section_name_tr"],
                    "section_name_nl": ch["section_name_nl"],
                    "section_name_fr": ch["section_name_fr"],
                }
            )

    used_gk = bool(parsed.used_general_knowledge) if active_mode == ANSWER_MODE_ENRICHED else False
    if active_mode == ANSWER_MODE_ENRICHED and not sources:
        used_gk = True

    return {
        "found": True,
        "language": lang,
        "answer": parsed.answer.strip(),
        "sources": sources,
        "answer_mode": active_mode,
        "used_general_knowledge": used_gk,
    }


def _merge_unique_chunks(primary: list[dict[str, Any]], secondary: list[dict[str, Any]], limit: int = RETRIEVAL_TOP_K) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for ch in [*primary, *secondary]:
        cid = int(ch["chunk_id"])
        if cid not in seen_ids:
            seen_ids.add(cid)
            merged.append(ch)
        if len(merged) >= limit:
            break
    return merged


def _try_get_query_embedding(question: str) -> list[float] | None:
    """Soru vektorunu bellek onbelleginden veya API'den alir; kota doluysa None doner."""
    cache_key = question.strip().lower()
    if cache_key in _QUERY_EMBED_CACHE:
        return _QUERY_EMBED_CACHE[cache_key]
    try:
        vec = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
        if len(_QUERY_EMBED_CACHE) >= _QUERY_EMBED_CACHE_MAX:
            _QUERY_EMBED_CACHE.pop(next(iter(_QUERY_EMBED_CACHE)))
        _QUERY_EMBED_CACHE[cache_key] = vec
        return vec
    except Exception:
        return None


def _expand_multilingual_keywords(question: str) -> list[str]:
    """Embedding kotasi dolu oldugunda farkli dildeki kaynaklari yakalamak icin anahtar kelime genisletir."""
    try:
        client = _get_client()
        resp = _generate_content_with_retry(
            client=client,
            model=get_generation_model(),
            contents=(
                "Extract 3 to 5 core topic keywords from the question below and provide their equivalents "
                "in Turkish, Dutch, French, and English for searching a religious/school knowledge base. "
                "Reply ONLY as a comma-separated list of single words (no explanations).\n\n"
                f"Question: {question}"
            ),
            config=types.GenerateContentConfig(temperature=0.0),
            max_retries=2,
        )
        raw = (resp.text or "").strip()
        words = [w.strip() for w in re.split(r"[,;\n]+", raw) if w.strip()]
        return words[:20]
    except Exception:
        return []


def _retrieve_chunks_resilient(
    question: str,
    query_embedding: list[float] | None,
    section_id: int | None,
    extra_keywords: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Vektor mevcutsa hibrit arama, kota doluysa 0-kota yerel anahtar kelime aramasi yapar."""
    if query_embedding is not None:
        chunks = db.search_similar_chunks(
            query_embedding,
            section_id=section_id,
            top_k=RETRIEVAL_TOP_K,
            query_text=question,
        )
        return [c for c in chunks if c["score"] >= MIN_SIMILARITY]

    return db.search_chunks_lexical(
        query_text=question,
        section_id=section_id,
        top_k=RETRIEVAL_TOP_K,
        extra_keywords=extra_keywords,
    )


def answer_question(
    question: str,
    ui_lang: str = "tr",
    section_id: int | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    active_mode = mode if mode in VALID_ANSWER_MODES else get_answer_mode()

    if db.count_total_chunks() == 0:
        if active_mode == ANSWER_MODE_ENRICHED:
            res = _generate_from_chunks(question, [], ui_lang, mode=active_mode)
            res["scope"] = "academic_only" if res["found"] else "none"
            return res
        lang = _detect_question_language(question, ui_lang)
        return {
            "found": False,
            "language": lang,
            "answer": t("no_sources_yet", lang),
            "sources": [],
            "scope": "none",
            "answer_mode": active_mode,
            "used_general_knowledge": False,
        }

    # Embedding kotasi doluysa hata vermek yerine 0-kota yerel aramaya otomatik gec
    query_embedding = _try_get_query_embedding(question)
    extra_keywords: list[str] | None = None
    if query_embedding is None:
        quick_hits = db.search_chunks_lexical(question, section_id=section_id, top_k=3)
        if len(quick_hits) < 2:
            extra_keywords = _expand_multilingual_keywords(question)

    detected_lang = ui_lang

    if section_id is not None:
        sec_chunks = _retrieve_chunks_resilient(
            question, query_embedding, section_id=section_id, extra_keywords=extra_keywords
        )

        if sec_chunks:
            if active_mode == ANSWER_MODE_ENRICHED and len(sec_chunks) < 4:
                global_extra = _retrieve_chunks_resilient(
                    question, query_embedding, section_id=None, extra_keywords=extra_keywords
                )
                combined = _merge_unique_chunks(sec_chunks, global_extra, limit=RETRIEVAL_TOP_K)
            else:
                combined = sec_chunks

            res = _generate_from_chunks(question, combined, ui_lang, mode=active_mode)
            detected_lang = res["language"]
            if res["found"]:
                res["scope"] = "section"
                return res

        all_chunks = _retrieve_chunks_resilient(
            question, query_embedding, section_id=None, extra_keywords=extra_keywords
        )
        if all_chunks:
            res = _generate_from_chunks(question, all_chunks, ui_lang, mode=active_mode)
            detected_lang = res["language"]
            if res["found"]:
                res["scope"] = "global_fallback"
                return res
    else:
        all_chunks = _retrieve_chunks_resilient(
            question, query_embedding, section_id=None, extra_keywords=extra_keywords
        )
        if all_chunks:
            res = _generate_from_chunks(question, all_chunks, ui_lang, mode=active_mode)
            detected_lang = res["language"]
            if res["found"]:
                res["scope"] = "global"
                return res

    if active_mode == ANSWER_MODE_ENRICHED:
        res = _generate_from_chunks(question, [], ui_lang, mode=active_mode)
        if res["found"]:
            res["scope"] = "academic_only"
            return res
        detected_lang = res["language"]

    final_lang = _detect_question_language(question, detected_lang)
    return {
        "found": False,
        "language": final_lang,
        "answer": t("not_found", final_lang),
        "sources": [],
        "scope": "none",
        "answer_mode": active_mode,
        "used_general_knowledge": False,
    }
