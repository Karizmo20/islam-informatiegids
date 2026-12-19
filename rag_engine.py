import json
import math
import os
import re
import time
import unicodedata
from typing import Any, Callable
from urllib.parse import quote_plus

from google import genai
from google.genai import types
from pydantic import BaseModel

import database as db
from translations import format_page_label, t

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
MIN_SIMILARITY = 0.28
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

VALID_ACADEMIC_CATEGORIES = (
    "primary_scripture",
    "classical_fiqh",
    "academic_encyclopedia",
    "pedagogy_framework",
    "general_academic",
)

# Soyut, dogrulanamaz şemsiye referans kalıpları (filtrelenir)
ABSTRACT_REF_EXACT_OR_SUBSTR = (
    "klasik sünni fıkıh geleneği",
    "klasik sunni fikih gelenegi",
    "klasik islam fıkhı",
    "klasik islam fikhi",
    "klassieke soennitische fiqh-traditie",
    "klassieke soennitische rechtstraditie",
    "klassieke islamitische rechtstraditie",
    "klassieke islamitische fiqh",
    "algemene islamitische bronnen",
    "algemene islamitische literatuur",
    "tradition juridique sunnite classique",
    "tradition classique du fiqh",
    "jurisprudence islamique classique",
    "sources islamiques classiques",
    "sources islamiques générales",
    "islam hukuku geleneği",
    "islam fıkıh geleneği",
    "genel islam kaynakları",
    "akademik islam literatürü",
    "ehli sünnet fıkıh geleneği",
    "dört mezhep fıkhı",
    "vier rechtsscholen",
    "quatre écoles juridiques",
)

CONCRETE_WORK_SIGNALS = (
    "quran", "qur'an", "koran", "kur'an", "kuran", "coran", "soera", "sourate", "sure", "sura",
    "bukhari", "buhari", "buhârî", "muslim", "müslim", "tirmidhi", "tirmizî", "tirmizi",
    "abu dawud", "ebû dâvûd", "ebu davud", "nasa'i", "nesâî", "ibn majah", "ibn mâce",
    "muwatta", "muvatta", "riyad", "riyâz", "nawawi", "nevevî", "nevevi",
    "brill", "encyclopaedia of islam", "encyclopedia of islam",
    "oxford", "cambridge", "routledge", "palgrave", "springer",
    "tdv", "islâm ansiklopedisi", "islam ansiklopedisi",
    "ibn rushd", "ibn rüşd", "averroes", "bidayat", "bidâyet",
    "marghinani", "merginânî", "hidayah", "hidâye",
    "qayrawani", "kayrevânî", "risala", "risâle",
    "ghazali", "gazzâlî", "gazali", "ihya", "ihyâ",
    "sarakhsi", "serahsî", "mabsut", "mebsût",
    "ibn qudamah", "ibn kudâme", "mughni", "muğnî",
    "kasani", "kâsânî", "badai", "bedâi",
    "ibn abidin", "ibn âbidîn", "radd al-muhtar",
    "shatibi", "şâtıbî", "muwafaqat", "muvâfakât",
    "onderwijs vlaanderen", "vlaams ministerie", "katholiek onderwijs",
    "go! onderwijs", "council of europe", "raad van europa", "conseil de l'europe",
    "signposts", "unesco", "ku leuven", "ugent", "universiteit", "université",
    "europese raad", "jackson", "esposito", "nasr", "kamali", "hallaq", "schacht",
    "coulson", "ramadan", "roald", "shadid", "koningsveld", "el-fadel", "abou el fadl",
    "vlaamse overheid", "fédération wallonie-bruxelles", "fw-b", "executief van de moslims",
    "exécutif des musulmans", "emb",
)

# NL / FR cevaplarda alıntı dışındaki Türkçe sızıntı tespiti
_TR_CHAR_RE = re.compile(r"[ğĞşŞıİ]")
_TR_WORD_RE = re.compile(
    r"\b(?:olarak|hakkında|okul\s+bağlamında|örneğin|ancak|öğrenci|öğretmen|"
    r"mezhep|mezhepler|fıkıh|suresi|maddesi|ayeti|hadisi|kaynaklarda|"
    r"ilgili|göre|nedir|nasıl|değildir|olabilir|gerekmektedir|uygulanır)\b",
    re.IGNORECASE,
)


class AcademicRefSchema(BaseModel):
    ref_code: str
    title: str
    category: str = "general_academic"
    note: str = ""
    lookup_term: str = ""


class RagAnswerSchema(BaseModel):
    found: bool
    detected_language: str
    answer: str
    used_chunk_ids: list[int] = []
    used_source_codes: list[str] = []
    used_general_knowledge: bool = False
    academic_references: list[AcademicRefSchema] = []


def _normalize_model_name(name: str) -> str:
    clean = (name or "").strip()
    if clean.startswith("models/"):
        clean = clean[len("models/") :]
    return clean


def _normalize_text_for_match(text: str) -> str:
    if not text:
        return ""
    text = text.replace("İ", "i").replace("I", "i").replace("ı", "i")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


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
    excluded = (
        "embedding", "imagen", "veo", "tts", "audio", "aqa",
        "robotics", "computer-use", "learnlm", "gemma",
    )
    try:
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            name = _normalize_model_name(raw_name)
            lower = name.lower()
            if not lower.startswith("gemini"):
                continue
            if any(tok in lower for tok in excluded):
                continue
            actions = (
                getattr(m, "supported_actions", None)
                or getattr(m, "supported_generation_methods", None)
                or []
            )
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

        is_query_task = task_type == "RETRIEVAL_QUERY"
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
                        break
                    wait_sec = _extract_retry_seconds(err_str, default_sec=62)
                    _sleep_with_callback(
                        wait_sec, initial_done + len(all_embeddings), display_total, progress_callback
                    )
                    sent_in_window = 0
                    window_start = time.monotonic()
                    continue

                if is_transient and attempt < max_retries - 1:
                    wait_sec = 2 if is_query_task else min(10 * (attempt + 1), 60)
                    _sleep_with_callback(
                        wait_sec, initial_done + len(all_embeddings), display_total, progress_callback
                    )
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


# ---------------- DİL ALGILAMA (HIZLI + KARARLI) ----------------

def detect_question_language(question: str, fallback_lang: str = "tr") -> str:
    """TR / NL / FR soru dilini hızlı sözlüksel sinyallerle tespit eder; belirsizse Gemini'ye sorar."""
    default = fallback_lang if fallback_lang in ("tr", "nl", "fr") else "tr"
    text = (question or "").strip()
    if not text:
        return default

    if re.search(r"[ğĞşŞıİ]", text):
        return "tr"

    low = text.lower()
    words = set(re.findall(r"[a-zàâäçéèêëîïôöùûüÿœæ'-]+", low))

    nl_signals = {
        "hoe", "wat", "waarom", "waar", "wanneer", "welke", "mogen", "mag",
        "moeten", "moet", "kunnen", "kan", "leerlingen", "leerling", "school",
        "scholen", "vasten", "hoofddoek", "gebed", "islamitische", "islam",
        "tijdens", "zonder", "volgens", "tussen", "altijd", "verboden", "verplicht",
        "vlaanderen", "vlaamse", "ouders", "leerkracht", "leraar", "les", "lessen",
        "krijgen", "eten", "drinken", "zwemmen", "feestdag", "suikerfeest",
        "offerfeest", "voor", "een", "het", "zijn", "wordt", "worden", "niet",
        "geen", "omgaan", "kinderen", "kind", "gelovige", "moslims", "moslim",
    }
    fr_signals = {
        "comment", "pourquoi", "quand", "quel", "quelle", "quels", "quelles",
        "peut", "peuvent", "doit", "doivent", "élève", "élèves", "école", "écoles",
        "jeûne", "jeûner", "voile", "prière", "prier", "islamique", "musulman",
        "musulmans", "musulmane", "pendant", "selon", "avec", "sans", "dans",
        "pour", "une", "les", "des", "est-ce", "qu'est-ce", "autorisé", "interdit",
        "obligatoire", "parents", "enseignant", "professeur", "cours", "natation",
        "fête", "ramadan", "halal", "manger", "boire", "enfant", "enfants", "sont",
        "cette", "cet", "chez", "entre", "faut", "faut-il",
    }
    tr_signals = {
        "nedir", "nasil", "neden", "niye", "hangi", "kim", "kac", "okul", "okulda",
        "ogrenci", "ogretmen", "veli", "oruc", "namaz", "basortusu", "helal",
        "haram", "bayram", "ramazan", "kurban", "abdest", "cuma", "mezhep",
        "gore", "icin", "hakkinda", "yapilir", "yapmali", "olur", "olmaz",
        "var", "yok", "gerekir", "caiz", "vacip", "farz", "sunnet", "musluman",
        "islamda", "islami", "nelerdir", "neler", "kurallari", "uygulama",
    }

    nl_score = len(words & nl_signals)
    fr_score = len(words & fr_signals)
    tr_score = len(words & tr_signals)

    if re.search(r"[éèêàùçœ]", low) and not re.search(r"[ğşşı]", low):
        fr_score += 2
    if re.search(r"\b\w*(?:ij|oe|eu|ui|aa|ee|oo)\w*\b", low):
        nl_score += 1

    scores = [("tr", tr_score), ("nl", nl_score), ("fr", fr_score)]
    scores.sort(key=lambda x: x[1], reverse=True)
    if scores[0][1] >= 2 and scores[0][1] > scores[1][1]:
        return scores[0][0]
    if scores[0][1] >= 1 and scores[1][1] == 0:
        return scores[0][0]

    try:
        client = _get_client()
        resp = _generate_content_with_retry(
            client=client,
            model=get_generation_model(),
            contents=(
                "Detect the language of the following text. "
                "Reply with ONLY one two-letter code: 'tr' for Turkish, 'nl' for Dutch, or 'fr' for French. "
                f"If unclear, reply '{default}'.\n\nText: {text}"
            ),
            config=types.GenerateContentConfig(temperature=0.0),
            max_retries=2,
        )
        code = (resp.text or "").strip().lower()[:2]
        return code if code in ("tr", "nl", "fr") else default
    except Exception:
        return default


def _detect_question_language(question: str, fallback_lang: str) -> str:
    return detect_question_language(question, fallback_lang)


# ---------------- DOĞRULANABİLİR KAYNAKÇA VE URL ÇÖZÜMLEYİCİ ----------------

def _make_excerpt(text: str, max_len: int = 380) -> str:
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if len(clean) <= max_len:
        return clean
    cut = clean[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or clean[:max_len]) + "…"


def is_concrete_academic_reference(title: str, note: str = "", category: str = "") -> bool:
    """
    'Klasik Sünni Fıkıh Geleneği' gibi soyut, doğrulanamaz şemsiye ifadeleri reddeder.
    Somut birincil metin, yazarlı eser, ansiklopedi maddesi veya resmi eğitim çerçevesini kabul eder.
    """
    t_clean = (title or "").strip()
    if len(t_clean) < 5:
        return False

    t_low = t_clean.lower()
    t_norm = _normalize_text_for_match(t_clean)

    for bad in ABSTRACT_REF_EXACT_OR_SUBSTR:
        if bad in t_low or _normalize_text_for_match(bad) in t_norm:
            if not re.search(r"\d{1,3}\s*[:/]\s*\d{1,3}", t_clean) and not any(
                sig in t_low for sig in CONCRETE_WORK_SIGNALS
            ):
                return False

    if re.search(r"\b\d{1,3}\s*[:/]\s*\d{1,3}\b", t_clean):
        return True

    combined_low = f"{t_low} {(note or '').lower()}"
    if any(sig in combined_low for sig in CONCRETE_WORK_SIGNALS):
        return True

    if re.search(r"\(\s*(?:19|20)\d{2}\s*\)", t_clean):
        return True

    if any(sep in t_clean for sep in ("—", "–", ":", "«", '"', "'")):
        generic_words = {
            "gelenek", "geleneği", "traditie", "tradition",
            "genel", "algemene", "générales", "kaynaklar", "bronnen",
        }
        tokens = set(re.findall(r"[a-zà-ÿğüşöçı]+", t_low))
        if not (tokens & generic_words) or len(t_clean) > 32:
            return True

    return False


def _is_tdv_reference(title: str) -> bool:
    low = (title or "").lower()
    return ("tdv" in low) or ("islâm ansiklopedisi" in low) or ("islam ansiklopedisi" in low)


def _extract_lookup_phrase(title: str, lookup_term: str = "") -> str:
    if lookup_term and lookup_term.strip():
        return lookup_term.strip()
    m = re.search(r"['\"«“]([^'\"»”]{2,80})['\"»”]", title or "")
    if m:
        return m.group(1).strip()
    parts = re.split(r"\s*[—–:]\s*", title or "", maxsplit=1)
    if len(parts) == 2 and len(parts[1].strip()) >= 2:
        cleaned = re.sub(
            r"\b(?:maddesi|artikel|article|entry|lemma)\b",
            "",
            parts[1],
            flags=re.IGNORECASE,
        ).strip(" .,-\"'")
        if cleaned:
            return cleaned
    return (title or "").strip()


def resolve_academic_ref_url(
    title: str,
    category: str = "general_academic",
    note: str = "",
    lookup_term: str = "",
) -> tuple[str, str]:
    """
    Akademik referans için LLM uydurması olmadan deterministik, gerçek ve tıklanabilir URL üretir.
    """
    t_str = (title or "").strip()
    t_low = t_str.lower()
    combined = f"{t_low} {(note or '').lower()}"

    is_hadith = any(
        h in combined
        for h in (
            "bukhari", "buhari", "buhârî", "muslim", "müslim", "tirmidhi", "tirmizî",
            "tirmizi", "abu dawud", "ebû dâvûd", "ebu davud", "nasa'i", "nesâî",
            "ibn majah", "ibn mâce", "muwatta", "muvatta", "hadith", "hadis", "riyad", "riyâz",
        )
    )

    if not is_hadith:
        m_q = re.search(r"\b(\d{1,3})\s*[:/]\s*(\d{1,3})\b", t_str) or re.search(
            r"\b(\d{1,3})\s*[:/]\s*(\d{1,3})\b", note or ""
        )
        if m_q and (
            category == "primary_scripture"
            or any(
                k in combined
                for k in ("quran", "qur'an", "koran", "kur'an", "kuran", "coran", "soera", "sourate", "sure", "sura", "ayet", "vers")
            )
        ):
            surah, ayah = int(m_q.group(1)), int(m_q.group(2))
            if 1 <= surah <= 114 and 1 <= ayah <= 286:
                return f"https://quran.com/{surah}/{ayah}", "Quran.com"

    if is_hadith:
        term = _extract_lookup_phrase(t_str, lookup_term)
        return f"https://sunnah.com/search?q={quote_plus(term)}", "Sunnah.com"

    if "brill" in t_low or "encyclopaedia of islam" in t_low or "encyclopedia of islam" in t_low:
        term = _extract_lookup_phrase(t_str, lookup_term)
        return f"https://referenceworks.brill.com/search?q={quote_plus(term)}", "Brill — Encyclopaedia of Islam"

    if "oxford" in t_low:
        term = _extract_lookup_phrase(t_str, lookup_term)
        return f"https://oxfordre.com/religion/search?q={quote_plus(term)}", "Oxford Research Encyclopedia"

    if (
        "signposts" in combined
        or "council of europe" in combined
        or "raad van europa" in combined
        or "conseil de l'europe" in combined
    ):
        return "https://www.coe.int/en/web/edc/signposts", "Council of Europe — Signposts"

    if "onderwijs vlaanderen" in combined or "vlaams ministerie van onderwijs" in combined:
        return "https://onderwijs.vlaanderen.be/", "Onderwijs Vlaanderen"

    if "katholiek onderwijs vlaanderen" in combined:
        return "https://www.katholiekonderwijs.vlaanderen/", "Katholiek Onderwijs Vlaanderen"

    if "go! onderwijs" in combined or "go! gemeenschapsonderwijs" in combined:
        return "https://www.g-o.be/", "GO! onderwijs"

    if "unesco" in combined:
        return f"https://unesdoc.unesco.org/search/{quote_plus(_extract_lookup_phrase(t_str, lookup_term))}", "UNESCO"

    if _is_tdv_reference(t_str):
        term = _extract_lookup_phrase(t_str, lookup_term)
        return f"https://islamansiklopedisi.org.tr/arama/?q={quote_plus(term)}", "TDV İslâm Ansiklopedisi"

    clean_query = _extract_lookup_phrase(t_str, lookup_term)
    scholar_q = t_str if len(t_str) <= 110 else clean_query
    return f"https://scholar.google.com/scholar?q={quote_plus(scholar_q)}", "Google Scholar"


def enrich_academic_refs(refs: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """
    Tüm akademik referans kayıtlarının (eski önbellek/onaylı kartlar dahil) doğrulanmış URL,
    url_label ve ref_code/code alanlarına sahip olmasını garanti eder.
    """
    enriched: list[dict[str, Any]] = []
    for idx, ref in enumerate(refs or [], start=1):
        if not isinstance(ref, dict):
            continue
        item = dict(ref)
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        cat = str(item.get("category", "general_academic")).strip().lower()
        if cat not in VALID_ACADEMIC_CATEGORIES:
            cat = "general_academic"
        item["category"] = cat
        code = str(item.get("ref_code") or item.get("code") or f"A{idx}").strip().upper().strip("[]")
        if not re.match(r"^A\d+$", code):
            code = f"A{idx}"
        item["ref_code"] = code
        item["code"] = code
        if not str(item.get("url") or "").strip():
            url, label = resolve_academic_ref_url(
                title=title,
                category=cat,
                note=str(item.get("note", "")),
                lookup_term=str(item.get("lookup_term", "")),
            )
            item["url"] = url
            item["url_label"] = label
        elif not str(item.get("url_label") or "").strip():
            _, label = resolve_academic_ref_url(
                title=title,
                category=cat,
                note=str(item.get("note", "")),
                lookup_term=str(item.get("lookup_term", "")),
            )
            item["url_label"] = label
        enriched.append(item)
    return enriched


def _filter_sort_and_remap_academic_refs(
    answer_text: str,
    raw_refs: list[Any],
) -> tuple[str, list[dict[str, Any]]]:
    """
    1. Soyut/genel referansları eler.
    2. Birincil kaynaklar ve uluslararası/Avrupa akademik eserleri TDV'nin önüne alır.
    3. Deterministik tıklanabilir URL ekler.
    4. Metindeki [A#] kodlarını boşluksuz sıralı (A1, A2, ...) yeniden numaralandırır.
    """
    kept: list[tuple[str, dict[str, Any]]] = []
    seen_titles: set[str] = set()

    for idx, ref in enumerate(raw_refs or [], start=1):
        if isinstance(ref, BaseModel):
            ref_dict = ref.model_dump()
        elif isinstance(ref, dict):
            ref_dict = ref
        else:
            continue

        title = str(ref_dict.get("title", "")).strip()
        note = str(ref_dict.get("note", "")).strip()
        lookup_term = str(ref_dict.get("lookup_term", "")).strip()
        cat = str(ref_dict.get("category", "general_academic")).strip().lower()
        if cat not in VALID_ACADEMIC_CATEGORIES:
            cat = "general_academic"
        old_code = str(ref_dict.get("ref_code") or ref_dict.get("code") or f"A{idx}").strip().upper().strip("[]")
        if not re.match(r"^A\d+$", old_code):
            old_code = f"A{idx}"

        if not is_concrete_academic_reference(title, note=note, category=cat):
            continue

        norm_title = _normalize_text_for_match(title)
        if norm_title in seen_titles:
            continue
        seen_titles.add(norm_title)

        url, url_label = resolve_academic_ref_url(
            title=title,
            category=cat,
            note=note,
            lookup_term=lookup_term,
        )
        kept.append(
            (
                old_code,
                {
                    "ref_code": old_code,
                    "code": old_code,
                    "title": title,
                    "category": cat,
                    "note": note,
                    "lookup_term": lookup_term,
                    "url": url,
                    "url_label": url_label,
                },
            )
        )

    def _priority(pair: tuple[str, dict[str, Any]]) -> int:
        _, item = pair
        if _is_tdv_reference(item["title"]):
            return 3
        cat = item["category"]
        if cat == "primary_scripture":
            return 0
        if cat in ("academic_encyclopedia", "pedagogy_framework"):
            return 1
        return 2

    kept.sort(key=_priority)
    kept = kept[:5]

    old_to_new: dict[str, str] = {}
    final_refs: list[dict[str, Any]] = []
    for new_idx, (old_code, item) in enumerate(kept, start=1):
        new_code = f"A{new_idx}"
        old_to_new[old_code] = new_code
        new_item = dict(item)
        new_item["ref_code"] = new_code
        new_item["code"] = new_code
        final_refs.append(new_item)

    if answer_text:
        pattern = re.compile(r"\s*\[(A\d+)\]")

        def _repl(match: re.Match[str]) -> str:
            old_c = match.group(1)
            if old_c in old_to_new:
                prefix = " " if match.group(0).startswith(" ") else ""
                return f"{prefix}[{old_to_new[old_c]}]"
            return ""

        answer_text = pattern.sub(_repl, answer_text)
        answer_text = re.sub(r"[ \t]{2,}", " ", answer_text)
        answer_text = re.sub(r"\s+([.,;:])", r"\1", answer_text)

    return answer_text.strip(), final_refs


def _normalize_k_citation_codes(
    answer_text: str,
    sources: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Kullanılan [K#] kodlarını boşluksuz sıralı [K1], [K2], ... biçimine getirir."""
    if not sources:
        return answer_text, []

    old_to_new: dict[str, str] = {}
    reindexed: list[dict[str, Any]] = []
    for new_idx, src in enumerate(sources, start=1):
        old_code = str(src.get("ref_code") or src.get("code") or f"K{new_idx}").strip().upper().strip("[]")
        new_code = f"K{new_idx}"
        old_to_new[old_code] = new_code
        item = dict(src)
        item["ref_code"] = new_code
        item["code"] = new_code
        reindexed.append(item)

    if old_to_new and answer_text:
        pattern = re.compile(r"\[(K\d+)\]")
        answer_text = pattern.sub(lambda m: f"[{old_to_new.get(m.group(1), m.group(1))}]", answer_text)

    return answer_text, reindexed


# ---------------- DİL SAFLIĞI KORUYUCUSU (NL / FR) ----------------

def _has_turkish_leakage(text: str, target_lang: str) -> bool:
    if target_lang not in ("nl", "fr") or not text:
        return False
    without_quotes = re.sub(r"[«“\"'][^»”\"']{3,350}[»”\"']", " ", text)
    without_quotes = re.sub(r"TDV\s+İslâm\s+Ansiklopedisi", " ", without_quotes, flags=re.IGNORECASE)
    if _TR_CHAR_RE.search(without_quotes):
        return True
    if _TR_WORD_RE.search(without_quotes):
        return True
    return False


def _strip_json_fences(raw: str) -> str:
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_json_dict(raw: str) -> dict[str, Any] | None:
    cleaned = _strip_json_fences(raw)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


def _sanitize_target_language(
    answer_text: str,
    academic_refs: list[dict[str, Any]],
    target_lang: str,
) -> tuple[str, list[dict[str, Any]]]:
    """NL veya FR cevapta alıntı dışında Türkçe sızıntı tespit edilirse [K#]/[A#] korunarak temizler."""
    if target_lang not in ("nl", "fr"):
        return answer_text, academic_refs

    ans_leaked = _has_turkish_leakage(answer_text, target_lang)
    refs_leaked = any(
        _has_turkish_leakage(f"{r.get('title', '')} {r.get('note', '')}", target_lang)
        for r in academic_refs
    )
    if not ans_leaked and not refs_leaked:
        return answer_text, academic_refs

    lang_name = "Nederlands" if target_lang == "nl" else "Français"
    payload = {
        "answer": answer_text,
        "academic_references": [
            {"ref_code": r["ref_code"], "title": r["title"], "note": r.get("note", "")}
            for r in academic_refs
        ],
    }

    prompt = (
        f"You are a native {lang_name} academic editor. Rewrite the JSON below so that it is written "
        f"100% in natural, idiomatic {lang_name}, with ZERO Turkish words or Turkish suffixes outside "
        f"verbatim scripture quotes in quotation marks. Replace any leaked Turkish words (e.g. 'maddesi', "
        f"'suresi', 'fıkıh', 'mezhep', 'okul bağlamında') with natural {lang_name} terminology. "
        f"Keep the proper title 'TDV İslâm Ansiklopedisi' unchanged if present, but write its note in {lang_name}. "
        f"CRITICAL: Keep every [K1], [K2], [A1], [A2] marker and all factual details intact.\n\n"
        f"Return ONLY valid JSON with keys 'answer' and 'academic_references' "
        f"(array of objects with 'ref_code', 'title', 'note').\n\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )

    try:
        client = _get_client()
        resp = _generate_content_with_retry(
            client=client,
            model=get_generation_model(),
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
            max_retries=2,
        )
        parsed = _parse_json_dict(resp.text or "")
        if parsed:
            new_ans = str(parsed.get("answer") or answer_text).strip()
            ref_updates = {
                str(r.get("ref_code") or r.get("code") or ""): r
                for r in (parsed.get("academic_references") or [])
                if isinstance(r, dict)
            }
            updated_refs: list[dict[str, Any]] = []
            for r in academic_refs:
                item = dict(r)
                upd = ref_updates.get(item["ref_code"])
                if upd:
                    if str(upd.get("title", "")).strip():
                        item["title"] = str(upd["title"]).strip()
                    if str(upd.get("note", "")).strip():
                        item["note"] = str(upd["note"]).strip()
                updated_refs.append(item)
            return new_ans, enrich_academic_refs(updated_refs)
    except Exception:
        pass

    return answer_text, academic_refs


# ---------------- ANA DİLİNDE İSTEMLER (TR / NL / FR) ----------------

def _build_strict_instruction(target_lang: str) -> str:
    if target_lang == "nl":
        return """Je bent een deskundige, objectieve onderwijs- en islamadviseur voor leraren en schoolteams in het Vlaamse en Belgische secundair onderwijs.
Schrijf je volledige antwoord UITSLUITEND in natuurlijk, verzorgd Nederlands. Gebruik nergens Turkse woorden buiten letterlijke citaten tussen aanhalingstekens.

REGELS (STRIKTE BRONMODUS):
1. Baseer je antwoord UITSLUITEND op de aangeleverde archiefbronnen ([K1], [K2], ...). Voeg geen externe kennis toe. Zet `used_general_knowledge` altijd op `false` en `academic_references` op `[]`.
2. Als de archiefbronnen het antwoord niet bevatten, zet `found` op `false`, `answer` op `""` en `used_chunk_ids` op `[]`.
3. Voeg op de relevante plek bronverwijzingen toe met `[K1]`, `[K2]` enz. Vul zowel `used_chunk_ids` (de CHUNK_ID-nummers) als `used_source_codes` (bijv. `["K1"]`) volledig in.
4. Schrijf in natuurlijke, vloeiende adviesstijl — zonder star sjabloon of mechanische kopjes. Open met een heldere kernparagraaf (2-3 zinnen) en gebruik alleen opsommingstekens (2-4 punten) wanneer meerdere nuances dat verhelderen.
5. Citeer Koranverzen of hadiths die in een bron voorkomen getrouw (verzin nooit vers- of hadithnummers) en voeg zo nodig een korte Nederlandse toelichting toe.
6. Zet `detected_language` op `"nl"`.""".strip()

    if target_lang == "fr":
        return """Vous êtes un conseiller pédagogique et spécialiste des études islamiques, objectif et nuancé, auprès des enseignants du secondaire en Belgique et en Europe.
Rédigez l'intégralité de votre réponse EXCLUSIVEMENT dans un français naturel et soigné. N'utilisez aucun mot turc en dehors de citations textuelles entre guillemets.

RÈGLES (MODE SOURCES STRICT) :
1. Fondez votre réponse EXCLUSIVEMENT sur les sources d'archives fournies ([K1], [K2], ...). N'ajoutez aucune connaissance externe. Mettez toujours `used_general_knowledge` à `false` et `academic_references` à `[]`.
2. Si les sources ne contiennent pas la réponse, mettez `found` à `false`, `answer` à `""` et `used_chunk_ids` à `[]`.
3. Ajoutez les citations `[K1]`, `[K2]`, etc. à la fin des phrases concernées et remplissez `used_chunk_ids` (les numéros CHUNK_ID) ainsi que `used_source_codes` (ex. `["K1"]`).
4. Adoptez une prose fluide et naturelle, sans modèle rigide ni sous-titres mécaniques. Commencez par un paragraphe direct (2-3 phrases), puis utilisez 2 à 4 puces concises uniquement si plusieurs nuances le justifient.
5. Restituez fidèlement tout verset coranique ou hadith présent dans les sources (n'inventez jamais de numéro) avec une brève explication en français si nécessaire.
6. Mettez `detected_language` à `"fr"`.""".strip()

    return """Sen Avrupa/Belçika ortaokul ve lise öğretmenleri için çalışan, tarafsız ve akademik bir İslam bilgi rehberi danışmanısın.
Cevabını tamamen akıcı, açık ve profesyonel Türkçe ile yaz.

KURALLAR (SIKI KAYNAK MODU):
1. Cevabını YALNIZCA aşağıda verilen kurum arşivi kaynaklarına ([K1], [K2], ...) dayandır. Dışarıdan yeni bilgi veya yorum ekleme. `used_general_knowledge` her zaman `false`, `academic_references` her zaman `[]` olsun.
2. Verilen kaynaklar soruyu yanıtlamaya yetmiyorsa `found` değerini `false`, `answer` alanını `""`, `used_chunk_ids` listesini `[]` yap.
3. Dayandığın cümlelerin sonuna `[K1]`, `[K2]` kodlarını ekle; kullandığın tüm kaynakların `PARÇA_ID` numaralarını `used_chunk_ids` listesine ve kodlarını `used_source_codes` listesine yaz.
4. Doğal ve akıcı bir danışman üslubu kullan; robotik veya kalıplaşmış şablon başlıklarından kaçın. İlk 2-3 cümlede doğrudan cevap ver; birden fazla belirgin boyut varsa 2-4 kısa maddeyle aç.
5. Kaynakta geçen Kur'an ayeti veya hadis metinlerini bozmadan aktar; kaynakta olmayan ayet veya hadis numarası uydurma.
6. `detected_language` değerini `"tr"` yap.""".strip()


def _build_enriched_instruction(target_lang: str) -> str:
    if target_lang == "nl":
        return """Je bent een gezaghebbende, objectieve adviseur in islamstudies en Europees/Vlaams secundair onderwijs voor leraren, directies en leerlingenbegeleiders.

TAALREGEL (ZEER BELANGRIJK):
- Schrijf het VOLLEDIGE antwoord én alle notities in `academic_references` 100% in natuurlijk, idiomatisch Nederlands.
- Gebruik GEEN enkel Turks woord of Turkse uitgang (geen 'maddesi', 'suresi', 'mezhep', 'fıkıh', 'okul bağlamında'). Gebruik Nederlandse termen ('soera', 'fiqh', 'rechtsschool', 'artikel', 'secundair onderwijs', 'leerlingen').
- Zet `detected_language` op `"nl"`.

STIJL & OPBOUW (NATUURLIJK, GEEN STAR SJABLOON):
- Schrijf zoals een deskundige, behulpzame collega: helder, genuanceerd, neutraal en concreet (ca. 130-230 woorden).
- Gebruik GEEN kunstmatige, steeds herhaalde vaste kopjes zoals "In de schoolcontext:" wanneer de vraag niet concreet over het schoolleven gaat.
- Begin met een heldere kernparagraaf (2-3 zinnen) die de vraag direct beantwoordt.
- Werk waar inhoudelijk nuttig 2-4 beknopte aandachtspunten uit (bijv. onderscheid tussen religieuze kern en culturele gewoontes, of diversiteit tussen hanafitische en malikitische rechtsscholen in België — alleen waar relevant). Verweef een praktisch handvat voor scholen natuurlijk in de tekst als de vraag het schoolleven raakt.
- Als de vraag volledig losstaat van islam, moslimleerlingen, religie of het schoolleven, zet `found` op `false`.

BRONHIËRARCHIE EN VERIFIEERBARE REFERENTIES (CRUCIAAL):
1. Geef altijd voorrang aan het instellingsarchief ([K1], [K2], ...). Vul `used_chunk_ids` en `used_source_codes` in voor alle gebruikte archiefbronnen.
2. Voor academische achtergrond ([A1], [A2], ...) vermeld je UITSLUITEND concrete, verifieerbare werken — NOOIT vage verzamelnamen zoals "Klassieke soennitische fiqh-traditie" of "Algemene islamitische bronnen"!
3. Prioriteer bij [A#] primaire bronnen en internationale/Europese academische literatuur:
   - Primaire bronnen met exacte vindplaats: bijv. "Koran, Soera Al-Baqara 2:183-185", "Sahih al-Bukhari (Boek van het Vasten)"
   - Internationale naslagwerken: bijv. "Encyclopaedia of Islam, Third Edition (Brill) — 'Sawm'", "Oxford Research Encyclopedia of Religion — 'Islam in Europe'"
   - Concrete klassieke werken met auteur: bijv. "Ibn Rushd — Bidayat al-Mujtahid", "Al-Marghinani — Al-Hidayah", "Ibn Abi Zayd al-Qayrawani — Al-Risala"
   - Vlaamse / Europese onderwijskaders (indien relevant): bijv. "Council of Europe — Signposts", "Onderwijs Vlaanderen"
   - "TDV İslâm Ansiklopedisi" mag alleen als aanvullende (secundaire) bron naast internationale literatuur worden genoemd.
4. Vul bij elke [A#]-referentie `ref_code` ("A1", "A2"...), `title`, `category` (`primary_scripture`, `classical_fiqh`, `academic_encyclopedia`, `pedagogy_framework`, `general_academic`), `note` (1 korte Nederlandse zin) en `lookup_term` (korte Engelse of originele zoekterm, bijv. "Sawm") in. Lever 2 tot 4 concrete referenties wanneer academische aanvulling wordt gebruikt; als alles uitsluitend uit [K#] komt, laat `academic_references` leeg en `used_general_knowledge` op `false`.
5. Verzin nooit URL's, ISBN-nummers of onzekere vers-/hadithnummers.""".strip()

    if target_lang == "fr":
        return """Vous êtes un conseiller reconnu en études islamiques et en pédagogie de l'enseignement secondaire en Belgique et en Europe auprès des enseignants et équipes éducatives.

RÈGLE LINGUISTIQUE (ESSENTIELLE) :
- Rédigez l'INTÉGRALITÉ de la réponse et des notes de `academic_references` à 100 % dans un français naturel et soigné.
- N'utilisez AUCUN mot turc ni suffixe turc (pas de 'maddesi', 'suresi', 'fıkıh', 'mezhep', 'okul bağlamında'). Employez la terminologie française académique ('sourate', 'fiqh', 'école juridique', 'article').
- Mettez `detected_language` à `"fr"`.

STYLE ET STRUCTURE (PROSE NATURELLE, SANS MODÈLE RIGIDE) :
- Écrivez comme un collègue expert et nuancé : clair, objectif et concret (environ 130-230 mots).
- Évitez les sous-titres mécaniques répétés d'une réponse à l'autre (ne forcez pas "En contexte scolaire :" si la question ne porte pas sur la vie scolaire).
- Ouvrez par un paragraphe direct (2-3 phrases) répondant à l'essentiel, puis développez 2 à 4 points concis si plusieurs nuances s'imposent (distinction norme religieuse / coutume culturelle, diversité hanafite/malikite en Belgique lorsque c'est pertinent). Intégrez un repère pratique scolaire naturellement quand le sujet touche l'école.
- Si la question est totalement étrangère à l'islam, aux élèves musulmans ou à la vie scolaire, mettez `found` à `false`.

HIÉRARCHIE DES SOURCES ET RÉFÉRENCES VÉRIFIABLES (CRUCIAL) :
1. Donnez toujours la priorité aux archives de l'établissement ([K1], [K2], ...). Renseignez `used_chunk_ids` et `used_source_codes`.
2. Pour le cadre académique ([A1], [A2], ...), citez UNIQUEMENT des œuvres ou sources concrètes et vérifiables — JAMAIS d'intitulés vagues comme « Tradition juridique sunnite classique » ou « Sources islamiques générales » !
3. Priorisez les sources primaires et la littérature académique internationale/européenne :
   - Sources primaires précises : ex. « Coran, Sourate Al-Baqara 2:183-185 », « Sahih al-Bukhari (Livre du Jeûne) »
   - Ouvrages de référence internationaux : ex. « Encyclopaedia of Islam, Third Edition (Brill) — 'Sawm' », « Oxford Research Encyclopedia of Religion — 'Islam in Europe' »
   - Ouvrages classiques nommés avec auteur : ex. « Ibn Rushd — Bidayat al-Mujtahid », « Al-Marghinani — Al-Hidayah », « Ibn Abi Zayd al-Qayrawani — Al-Risala »
   - Cadres éducatifs européens/belges (si pertinent) : ex. « Conseil de l'Europe — Signposts »
   - « TDV İslâm Ansiklopedisi » ne peut être citée qu'en complément secondaire aux côtés de sources internationales.
4. Pour chaque référence [A#], renseignez `ref_code` ("A1"...), `title`, `category` (`primary_scripture`, `classical_fiqh`, `academic_encyclopedia`, `pedagogy_framework`, `general_academic`), `note` (1 phrase en français) et `lookup_term` (terme court de recherche, ex. "Sawm"). Fournissez 2 à 4 références concrètes lorsqu'un apport académique est utilisé ; si tout provient uniquement de [K#], laissez `academic_references` vide et `used_general_knowledge` à `false`.
5. N'inventez jamais d'URL, d'ISBN ou de numéro de verset/hadith incertain.""".strip()

    return """Sen Avrupa/Belçika ortaokul ve lise öğretmenleri ile okul yönetimlerine rehberlik eden, akademik ilahiyat ve eğitim danışmanısın.
Cevabını ve tüm referans notlarını akıcı, anlaşılır, tarafsız ve güvenilir Türkçe ile yaz. `detected_language` alanını `"tr"` yap.

ÜSLUP VE YAPI (DOĞAL, ŞABLONSUZ ANLATIM):
- Bir akademisyen-eğitim danışmanı gibi doğal, net ve dengeli konuş (ortalama 130-230 kelime); her cevaba kopyalanmış robotik şablon başlıklar kullanma (soru okul pratiğine dokunmuyorsa zorla "Okul Bağlamında:" başlığı açma).
- İlk 2-3 cümlede sorunun özünü doğrudan yanıtla.
- Konunun farklı boyutları veya pratik nüansları varsa 2-4 kısa maddeyle aç (dinî hüküm ile kültürel alışkanlık ayrımı, Belçika'daki Hanefî/Mâlikî uygulama farklılıkları — yalnızca konuya uygunsa). Soru ders, yemek, spor, bayram, kıyafet veya veli iletişimine dokunuyorsa öğretmenler için somut bir okul önerisini anlatıma doğal biçimde yedir.
- Soru İslam, Müslüman öğrenciler, din bilgisi veya okul hayatıyla tamamen ilgisizse `found` alanını `false` yap.

KAYNAK HİYERARŞİSİ VE DOĞRULANABİLİR REFERANSLAR (ÇOK ÖNEMLİ):
1. Öncelik her zaman kurum arşivindeki kaynaklardadır ([K1], [K2], ...). Kullandığın tüm parçaların `PARÇA_ID` değerlerini `used_chunk_ids` ve kodlarını `used_source_codes` listesine ekle.
2. Akademik bağlam için ([A1], [A2], ...) YALNIZCA somut ve doğrulanabilir eserler belirt — "Klasik Sünni Fıkıh Geleneği", "Genel İslam Kaynakları" gibi soyut ve kontrol edilemeyen şemsiye ifadeler ASLA YAZMA!
3. [A#] referanslarında önceliği birincil kaynaklara, uluslararası/Avrupa akademik literatürüne ve yazarlı klasik eserlere ver:
   - Birincil kaynaklar (kesin yer belirterek): ör. "Kur'an-ı Kerim, Bakara Suresi 2:183-185", "Sahîh-i Buhârî (Oruç Kitabı)"
   - Uluslararası akademik başvuru eserleri: ör. "Encyclopaedia of Islam, Third Edition (Brill) — 'Sawm'", "Oxford Research Encyclopedia of Religion — 'Islam in Europe'"
   - Yazarlı somut klasik eserler: ör. "İbn Rüşd — Bidâyetü'l-Müctehid", "el-Mergınânî — el-Hidâye", "İbn Ebî Zeyd el-Kayrevânî — er-Risâle"
   - Avrupa / Flaman eğitim çerçeveleri (uygunsa): ör. "Council of Europe — Signposts", "Onderwijs Vlaanderen"
   - "TDV İslâm Ansiklopedisi" somut madde adıyla (ör. "TDV İslâm Ansiklopedisi — 'Oruç'") uluslararası kaynakların yanında ikincil/tamamlayıcı kaynak olarak yer alabilir.
4. Her [A#] referansında `ref_code` ("A1"...), `title`, `category` (`primary_scripture`, `classical_fiqh`, `academic_encyclopedia`, `pedagogy_framework`, `general_academic`), `note` (1 kısa Türkçe cümle) ve `lookup_term` (kısa arama terimi, ör. "Sawm" veya "Oruç") alanlarını doldur. Akademik destek gerektiğinde 2 ila 4 somut referans ver; cevabın tamamı yalnızca [K#] kaynaklarından oluşuyorsa `academic_references` listesini boş ve `used_general_knowledge` alanını `false` bırak.
5. Asla uydurma URL, ISBN veya kesin emin olmadığın ayet/hadis numarası yazma.""".strip()


def _format_context_block(
    chunks: list[dict[str, Any]],
    target_lang: str,
) -> tuple[str, dict[int, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[int, str]]:
    labels = {
        "tr": {"src": "KAYNAK", "cid": "PARÇA_ID", "work": "Eser", "author": "Yazar/Kurum", "year": "Yıl", "loc": "Konum"},
        "nl": {"src": "BRON", "cid": "CHUNK_ID", "work": "Werk", "author": "Auteur/Instelling", "year": "Jaar", "loc": "Locatie"},
        "fr": {"src": "SOURCE", "cid": "CHUNK_ID", "work": "Ouvrage", "author": "Auteur/Institution", "year": "Année", "loc": "Emplacement"},
    }.get(target_lang, {"src": "SOURCE", "cid": "CHUNK_ID", "work": "Work", "author": "Author/Org", "year": "Year", "loc": "Location"})

    context_blocks: list[str] = []
    chunk_map: dict[int, dict[str, Any]] = {}
    loc_to_kcode: dict[tuple[str, str], str] = {}
    kcode_to_chunks: dict[str, list[dict[str, Any]]] = {}
    chunk_to_kcode: dict[int, str] = {}

    for ch in chunks:
        cid = int(ch["chunk_id"])
        chunk_map[cid] = ch
        loc_key = (ch["filename"], ch["page_label"])
        if loc_key not in loc_to_kcode:
            k_code = f"K{len(loc_to_kcode) + 1}"
            loc_to_kcode[loc_key] = k_code
            kcode_to_chunks[k_code] = []
        else:
            k_code = loc_to_kcode[loc_key]
        kcode_to_chunks[k_code].append(ch)
        chunk_to_kcode[cid] = k_code

        title_label = (ch.get("display_title") or "").strip() or db.clean_filename_to_title(ch["filename"])
        author_label = (ch.get("author_org") or "").strip()
        year_label = (ch.get("pub_year") or "").strip()
        pretty_loc = format_page_label(ch["page_label"], target_lang)

        meta_parts = [
            f"{labels['src']}: {k_code}",
            f"{labels['cid']}: {cid}",
            f"{labels['work']}: {title_label}",
        ]
        if author_label:
            meta_parts.append(f"{labels['author']}: {author_label}")
        if year_label:
            meta_parts.append(f"{labels['year']}: {year_label}")
        meta_parts.append(f"{labels['loc']}: {pretty_loc}")
        context_blocks.append(f"[{' | '.join(meta_parts)}]\n{ch['content']}")

    if context_blocks:
        context_text = "\n\n---\n\n".join(context_blocks)
    else:
        empty_msg = {
            "nl": "(Geen directe archieftekst gevonden voor deze vraag.)",
            "fr": "(Aucun passage direct trouvé dans les archives pour cette question.)",
        }.get(target_lang, "(Bu soru için yüklü kaynaklarda doğrudan eşleşen bir parça bulunmadı.)")
        context_text = empty_msg

    return context_text, chunk_map, kcode_to_chunks, chunk_to_kcode


def _generate_from_chunks(
    question: str,
    chunks: list[dict[str, Any]],
    target_lang: str,
    mode: str | None = None,
) -> dict[str, Any]:
    client = _get_client()
    active_mode = mode if mode in VALID_ANSWER_MODES else get_answer_mode()

    context_text, chunk_map, kcode_to_chunks, chunk_to_kcode = _format_context_block(chunks, target_lang)

    if active_mode == ANSWER_MODE_STRICT:
        system_instruction = _build_strict_instruction(target_lang)
    else:
        system_instruction = _build_enriched_instruction(target_lang)

    prompt_headers = {
        "nl": ("VRAAG VAN DE GEBRUIKER", "ARCHIEFBRONNEN"),
        "fr": ("QUESTION DE L'UTILISATEUR", "SOURCES D'ARCHIVES"),
    }.get(target_lang, ("KULLANICI SORUSU", "YÜKLENEN KAYNAK PARÇALARI"))

    user_prompt = f"{prompt_headers[0]}:\n{question}\n\n{prompt_headers[1]}:\n{context_text}".strip()

    response = _generate_content_with_retry(
        client=client,
        model=get_generation_model(),
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=RagAnswerSchema,
        ),
    )

    parsed = RagAnswerSchema.model_validate_json(response.text)
    lang = target_lang if target_lang in ("tr", "nl", "fr") else (parsed.detected_language.strip().lower()[:2] or "tr")
    if lang not in ("tr", "nl", "fr"):
        lang = "tr"

    answer_text = (parsed.answer or "").strip()

    if not parsed.found or not answer_text:
        return {
            "found": False,
            "language": lang,
            "answer": t("not_found", lang),
            "sources": [],
            "academic_references": [],
            "evidence_level": "none",
            "answer_mode": active_mode,
            "used_general_knowledge": False,
        }

    # 1) Kullanılan arşivi (used_chunk_ids + used_source_codes + metin içi [K#]) birleştir
    ordered_chunk_ids: list[int] = []
    seen_cids: set[int] = set()

    for cid in parsed.used_chunk_ids or []:
        if cid in chunk_map and cid not in seen_cids:
            seen_cids.add(cid)
            ordered_chunk_ids.append(cid)

    cited_k_codes = list(parsed.used_source_codes or []) + re.findall(r"\[(K\d+)\]", answer_text)
    for raw_k in cited_k_codes:
        k_code = str(raw_k).strip().upper().strip("[]")
        for ch in kcode_to_chunks.get(k_code, []):
            cid = int(ch["chunk_id"])
            if cid not in seen_cids:
                seen_cids.add(cid)
                ordered_chunk_ids.append(cid)

    if not ordered_chunk_ids and chunks:
        if active_mode == ANSWER_MODE_STRICT:
            ordered_chunk_ids = [int(c["chunk_id"]) for c in chunks[:2]]
        elif not parsed.used_general_knowledge:
            ordered_chunk_ids = [int(c["chunk_id"]) for c in chunks[:2] if float(c.get("score", 0.0)) >= 0.35]

    seen_locs: set[tuple[str, str]] = set()
    sources: list[dict[str, Any]] = []
    for cid in ordered_chunk_ids:
        ch = chunk_map.get(cid)
        if not ch:
            continue
        loc_key = (ch["filename"], ch["page_label"])
        if loc_key in seen_locs:
            continue
        seen_locs.add(loc_key)
        k_code = chunk_to_kcode.get(cid, f"K{len(sources) + 1}")
        display_title = (ch.get("display_title") or "").strip() or db.clean_filename_to_title(ch["filename"])
        full_content = (ch.get("content") or "").strip()
        sources.append(
            {
                "ref_code": k_code,
                "code": k_code,
                "filename": ch["filename"],
                "display_title": display_title,
                "author_org": (ch.get("author_org") or "").strip(),
                "pub_year": (ch.get("pub_year") or "").strip(),
                "source_type": (ch.get("source_type") or "institution").strip() or "institution",
                "source_url": (ch.get("source_url") or "").strip(),
                "page_label": ch["page_label"],
                "section_name_tr": ch.get("section_name_tr", ""),
                "section_name_nl": ch.get("section_name_nl", ""),
                "section_name_fr": ch.get("section_name_fr", ""),
                "excerpt": _make_excerpt(full_content),
                "full_content": full_content,
            }
        )

    answer_text, sources = _normalize_k_citation_codes(answer_text, sources)

    # 2) Akademik referansları filtrele, önceliklendir, URL çözümle ve [A#] kodlarını eşle
    academic_refs: list[dict[str, Any]] = []
    if active_mode == ANSWER_MODE_ENRICHED and parsed.academic_references:
        answer_text, academic_refs = _filter_sort_and_remap_academic_refs(
            answer_text, parsed.academic_references
        )

    # 3) NL / FR cevaplarda Türkçe sızıntı kontrolü
    answer_text, academic_refs = _sanitize_target_language(answer_text, academic_refs, lang)

    used_gk = bool(parsed.used_general_knowledge or academic_refs) if active_mode == ANSWER_MODE_ENRICHED else False
    if active_mode == ANSWER_MODE_ENRICHED and not sources:
        used_gk = True

    if sources and not used_gk and not academic_refs:
        evidence_level = "archive_verified"
    elif sources and (used_gk or academic_refs):
        evidence_level = "hybrid_verified"
    else:
        evidence_level = "academic_general"

    return {
        "found": True,
        "language": lang,
        "answer": answer_text,
        "sources": sources,
        "academic_references": academic_refs,
        "evidence_level": evidence_level,
        "answer_mode": active_mode,
        "used_general_knowledge": used_gk,
        "from_qa_cache": False,
        "from_approved_faq": False,
    }


def _merge_unique_chunks(
    primary: list[dict[str, Any]],
    secondary: list[dict[str, Any]],
    limit: int = RETRIEVAL_TOP_K,
) -> list[dict[str, Any]]:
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
    force_refresh: bool = False,
) -> dict[str, Any]:
    active_mode = mode if mode in VALID_ANSWER_MODES else get_answer_mode()
    target_lang = detect_question_language(question, fallback_lang=ui_lang)

    # 1) Onaylı FAQ kartı birebir eşleşmesi (force_refresh değilse)
    if not force_refresh:
        try:
            faq_hit = db.find_matching_approved_faq(question, lang=target_lang, section_id=section_id)
            if faq_hit:
                faq_hit["academic_references"] = enrich_academic_refs(faq_hit.get("academic_references"))
                return faq_hit
        except Exception:
            pass

        # 2) Tutarlı QA Önbelleği kontrolü (aynı arşiv sürümü + mod + dil)
        try:
            cached_hit = db.find_qa_cache(
                question=question,
                lang=target_lang,
                section_id=section_id,
                answer_mode=active_mode,
            )
            if cached_hit:
                cached_hit["academic_references"] = enrich_academic_refs(cached_hit.get("academic_references"))
                return cached_hit
        except Exception:
            pass

    def _finalize_and_cache(res: dict[str, Any], scope: str) -> dict[str, Any]:
        res["scope"] = scope
        if res.get("found"):
            try:
                db.save_qa_cache(
                    question=question,
                    lang=res["language"],
                    section_id=section_id,
                    answer_mode=active_mode,
                    result=res,
                )
            except Exception:
                pass
        return res

    if db.count_total_chunks() == 0:
        if active_mode == ANSWER_MODE_ENRICHED:
            res = _generate_from_chunks(question, [], target_lang, mode=active_mode)
            return _finalize_and_cache(res, "academic_only" if res["found"] else "none")
        return {
            "found": False,
            "language": target_lang,
            "answer": t("no_sources_yet", target_lang),
            "sources": [],
            "academic_references": [],
            "evidence_level": "none",
            "scope": "none",
            "answer_mode": active_mode,
            "used_general_knowledge": False,
            "from_qa_cache": False,
            "from_approved_faq": False,
        }

    # Embedding kotası doluysa hata vermek yerine 0-kota yerel aramaya otomatik geç
    query_embedding = _try_get_query_embedding(question)
    extra_keywords: list[str] | None = None
    if query_embedding is None:
        quick_hits = db.search_chunks_lexical(question, section_id=section_id, top_k=3)
        if len(quick_hits) < 2:
            extra_keywords = _expand_multilingual_keywords(question)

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

            res = _generate_from_chunks(question, combined, target_lang, mode=active_mode)
            if res["found"]:
                return _finalize_and_cache(res, "section")

        all_chunks = _retrieve_chunks_resilient(
            question, query_embedding, section_id=None, extra_keywords=extra_keywords
        )
        if all_chunks:
            res = _generate_from_chunks(question, all_chunks, target_lang, mode=active_mode)
            if res["found"]:
                return _finalize_and_cache(res, "global_fallback")
    else:
        all_chunks = _retrieve_chunks_resilient(
            question, query_embedding, section_id=None, extra_keywords=extra_keywords
        )
        if all_chunks:
            res = _generate_from_chunks(question, all_chunks, target_lang, mode=active_mode)
            if res["found"]:
                return _finalize_and_cache(res, "global")

    if active_mode == ANSWER_MODE_ENRICHED:
        res = _generate_from_chunks(question, [], target_lang, mode=active_mode)
        if res["found"]:
            return _finalize_and_cache(res, "academic_only")

    return {
        "found": False,
        "language": target_lang,
        "answer": t("not_found", target_lang),
        "sources": [],
        "academic_references": [],
        "evidence_level": "none",
        "scope": "none",
        "answer_mode": active_mode,
        "used_general_knowledge": False,
        "from_qa_cache": False,
        "from_approved_faq": False,
    }
