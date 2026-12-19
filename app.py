import html
import json
import os

import streamlit as st
from dotenv import load_dotenv

import content_expert as expert
import database as db
import document_parser as parser
import folder_sync as fsync
import rag_engine as rag
from translations import DOC_LANGUAGES, LANGUAGES, SOURCE_TYPE_KEYS, format_page_label, t

ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(ENV_PATH, override=True)


def _load_cloud_secrets() -> bool:
    """Streamlit Community Cloud Secrets ayarlarini ortam degiskenlerine aktarir."""
    loaded = False
    try:
        for key in ("GEMINI_API_KEY", "ADMIN_PASSWORD", "GEMINI_MODEL", "HIDE_ADMIN_PANEL", "ANSWER_MODE"):
            if key in st.secrets:
                val = str(st.secrets[key]).strip()
                if val:
                    os.environ[key] = val
                    loaded = True
    except Exception:
        pass
    return loaded


IS_CLOUD_ENV = _load_cloud_secrets() and not os.path.exists(ENV_PATH)
HIDE_ADMIN_PANEL = os.getenv("HIDE_ADMIN_PANEL", "").strip().lower() in ("1", "true", "yes", "evet")

db.init_db()
try:
    fsync.ensure_section_folders()
except Exception:
    pass

st.set_page_config(
    page_title="Islam Informatiegids / İslam Bilgi Rehberi",
    page_icon="🏫",
    layout="wide",
)


def save_env_settings(
    api_key: str,
    admin_password: str,
    gemini_model: str | None = None,
    answer_mode: str | None = None,
) -> None:
    clean_key = api_key.strip().replace("\n", "").replace("\r", "")
    clean_pwd = admin_password.strip().replace("\n", "").replace("\r", "")
    if gemini_model is None:
        clean_model = os.getenv("GEMINI_MODEL", rag.DEFAULT_GENERATION_MODEL).strip()
    else:
        clean_model = gemini_model.strip().replace("\n", "").replace("\r", "")
    if clean_model.startswith("models/"):
        clean_model = clean_model[len("models/") :]
    if not clean_model:
        clean_model = rag.DEFAULT_GENERATION_MODEL
    clean_mode = (answer_mode or rag.get_answer_mode()).strip().lower()
    if clean_mode not in rag.VALID_ANSWER_MODES:
        clean_mode = rag.DEFAULT_ANSWER_MODE
    with open(ENV_PATH, "w", encoding="utf-8") as f:
        f.write(f"GEMINI_API_KEY={clean_key}\n")
        f.write(f"ADMIN_PASSWORD={clean_pwd}\n")
        f.write(f"GEMINI_MODEL={clean_model}\n")
        f.write(f"ANSWER_MODE={clean_mode}\n")
    os.environ["GEMINI_API_KEY"] = clean_key
    os.environ["ADMIN_PASSWORD"] = clean_pwd
    os.environ["GEMINI_MODEL"] = clean_model
    os.environ["ANSWER_MODE"] = clean_mode
    db.set_setting("answer_mode", clean_mode)
    load_dotenv(ENV_PATH, override=True)


# İlk kez açıldığında (.env / API anahtarı yoksa) ekrandan kolay kurulum sihirbazı
if not rag.is_api_key_configured():
    st.title("🏫 Okullar İçin İslam Bilgi Rehberi — İlk Kurulum")
    st.info(
        "Hoş geldiniz! Dosya düzenlemenize gerek yok. Uygulamanın çalışması için "
        "aşağıdaki iki bilgiyi bir kez girip kaydetmeniz yeterlidir."
    )
    st.markdown(
        """
        **Gemini API Anahtarını nasıl alırım?**
        1. [Google AI Studio (aistudio.google.com/apikey)](https://aistudio.google.com/apikey) adresine gidin ve Google hesabınızla giriş yapın.
        2. **"Create API key"** (API anahtarı oluştur) butonuna tıklayın.
        3. Çıkan uzun kodu kopyalayıp aşağıdaki ilk kutuya yapıştırın.
        """
    )
    with st.form("initial_setup_form"):
        setup_api_key = st.text_input(
            "1. Gemini API Anahtarınız (AIza... ile başlar)",
            type="password",
            placeholder="AIzaSy...",
        )
        setup_admin_pwd = st.text_input(
            "2. Yönetim Paneli İçin Belirlediğiniz Şifre",
            type="password",
            placeholder="Örn: OkulRehber2026",
        )
        setup_submit = st.form_submit_button("✅ Kaydet ve Uygulamayı Başlat", type="primary")

    if setup_submit:
        if not setup_api_key.strip() or not setup_admin_pwd.strip():
            st.error("Lütfen hem API anahtarını hem de yönetici şifresini doldurun.")
        else:
            save_env_settings(setup_api_key, setup_admin_pwd)
            st.success("Kurulum tamamlandı! Uygulama açılıyor...")
            st.rerun()
    st.stop()


# Temiz ve sade görünüm için stil
st.markdown(
    """
    <style>
    .source-pill {
        display: inline-block;
        background-color: #edf2f7;
        color: #2d3748;
        padding: 5px 10px;
        border-radius: 6px;
        font-size: 0.88em;
        margin: 4px 6px 4px 0;
    }
    .badge-approved {
        display: inline-block;
        background-color: #def7ec;
        color: #03543f;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8em;
        font-weight: 600;
        margin: 0 6px 8px 0;
    }
    .badge-ai {
        display: inline-block;
        background-color: #fef3c7;
        color: #92400e;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8em;
        font-weight: 600;
        margin: 0 6px 8px 0;
    }
    .badge-enriched {
        display: inline-block;
        background-color: #e0f2fe;
        color: #075985;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8em;
        font-weight: 600;
        margin: 0 6px 8px 0;
    }
    .badge-consistent {
        display: inline-block;
        background-color: #f3e8ff;
        color: #6b21a8;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78em;
        font-weight: 600;
        margin: 0 6px 8px 0;
    }
    .source-card {
        background-color: #f8fafc;
        border-left: 3px solid #0d9488;
        padding: 9px 12px;
        border-radius: 6px;
        margin: 6px 0;
        font-size: 0.9em;
        color: #1e293b;
        line-height: 1.5;
    }
    .academic-ref-card {
        background-color: #f8fafc;
        border-left: 3px solid #2563eb;
        padding: 9px 12px;
        border-radius: 6px;
        margin: 6px 0;
        font-size: 0.9em;
        color: #1e293b;
        line-height: 1.5;
    }
    .ref-code-k {
        display: inline-block;
        background-color: #ccfbf1;
        color: #115e59;
        font-weight: 700;
        font-size: 0.82em;
        padding: 1px 7px;
        border-radius: 4px;
        margin-right: 6px;
    }
    .ref-code-a {
        display: inline-block;
        background-color: #dbeafe;
        color: #1e40af;
        font-weight: 700;
        font-size: 0.82em;
        padding: 1px 7px;
        border-radius: 4px;
        margin-right: 6px;
    }
    .ref-meta-pill {
        display: inline-block;
        background-color: #e2e8f0;
        color: #334155;
        font-size: 0.78em;
        padding: 1px 7px;
        border-radius: 999px;
        margin-left: 6px;
    }
    .ref-link-btn {
        display: inline-block;
        background-color: #eff6ff;
        color: #1d4ed8 !important;
        border: 1px solid #bfdbfe;
        font-size: 0.78em;
        font-weight: 600;
        padding: 1px 8px;
        border-radius: 999px;
        margin-left: 6px;
        text-decoration: none !important;
    }
    .ref-link-btn:hover {
        background-color: #dbeafe;
    }
    .full-passage-details {
        margin-top: 8px;
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 0.88em;
        color: #334155;
    }
    .full-passage-details summary {
        cursor: pointer;
        font-weight: 600;
        color: #0f766e;
    }
    .full-passage-body {
        margin-top: 8px;
        white-space: pre-wrap;
        line-height: 1.55;
        max-height: 320px;
        overflow-y: auto;
    }
    .methodology-note {
        background-color: #f1f5f9;
        color: #475569;
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 0.83em;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Oturum başlangıç değerleri
if "lang" not in st.session_state:
    st.session_state.lang = "nl"
if "page" not in st.session_state:
    st.session_state.page = "home"
if "active_section_id" not in st.session_state:
    st.session_state.active_section_id = None
if "selected_card_id" not in st.session_state:
    st.session_state.selected_card_id = None
if "is_admin" not in st.session_state:
    st.session_state.is_admin = False


def get_localized(obj: dict, prefix: str, lang: str) -> str:
    return obj.get(f"{prefix}_{lang}") or obj.get(f"{prefix}_tr") or ""


def _safe_json_list(raw_val: str | list | None) -> list:
    if isinstance(raw_val, list):
        return raw_val
    if not raw_val:
        return []
    try:
        parsed = json.loads(raw_val)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _is_valid_http_url(url: str) -> bool:
    u = (url or "").strip().lower()
    return u.startswith("https://") or u.startswith("http://")


def _format_source_citation_parts(src: dict, display_lang: str, idx: int) -> dict[str, str]:
    ref_code = (src.get("ref_code") or src.get("code") or f"K{idx}").strip()
    title = (src.get("display_title") or "").strip() or db.clean_filename_to_title(src.get("filename", ""))
    author = (src.get("author_org") or "").strip()
    year = (src.get("pub_year") or "").strip()
    src_type_key = (src.get("source_type") or "institution").strip()
    if src_type_key not in SOURCE_TYPE_KEYS:
        src_type_key = "institution"
    src_type_label = t(f"src_type_{src_type_key}", display_lang)
    sec_name = get_localized(src, "section_name", display_lang)
    loc_text = format_page_label(src.get("page_label", ""), display_lang)
    excerpt = (src.get("excerpt") or "").strip()
    full_content = (src.get("full_content") or "").strip()
    source_url = (src.get("source_url") or "").strip()

    bib_pieces: list[str] = []
    if author:
        bib_pieces.append(f"{author} ({year})" if year else author)
    elif year:
        bib_pieces.append(f"({year})")
    bib_pieces.append(title)
    if loc_text:
        bib_pieces.append(loc_text)
    plain_line = f"[{ref_code}] " + " — ".join(bib_pieces)
    if sec_name:
        plain_line += f" ({sec_name})"
    if _is_valid_http_url(source_url):
        plain_line += f" | {source_url}"

    return {
        "ref_code": ref_code,
        "title": title,
        "author": author,
        "year": year,
        "src_type_label": src_type_label,
        "sec_name": sec_name,
        "loc_text": loc_text,
        "excerpt": excerpt,
        "full_content": full_content,
        "source_url": source_url,
        "plain_line": plain_line,
    }


def _build_copyable_bibliography(
    sources: list[dict],
    academic_refs: list[dict],
    display_lang: str,
) -> str:
    lines: list[str] = []
    if sources:
        lines.append(t("uploaded_sources_heading", display_lang) + ":")
        for idx, src in enumerate(sources, start=1):
            parts = _format_source_citation_parts(src, display_lang, idx)
            lines.append("- " + parts["plain_line"])
    if academic_refs:
        if lines:
            lines.append("")
        lines.append(t("academic_refs_heading", display_lang) + ":")
        for idx, ref in enumerate(academic_refs, start=1):
            code = (ref.get("ref_code") or ref.get("code") or f"A{idx}").strip()
            title = (ref.get("title") or "").strip()
            cat_key = (ref.get("category") or "general_academic").strip()
            cat_lbl = t(f"ref_cat_{cat_key}", display_lang)
            note = (ref.get("note") or "").strip()
            url = (ref.get("url") or "").strip()
            entry = f"- [{code}] {title} ({cat_lbl})"
            if note:
                entry += f" — {note}"
            if _is_valid_http_url(url):
                entry += f" | {url}"
            lines.append(entry)
    return "\n".join(lines).strip()


def render_citations_panel(
    sources: list[dict] | None,
    academic_refs: list[dict] | None,
    evidence_level: str | None,
    display_lang: str,
) -> None:
    sources = sources or []
    academic_refs = rag.enrich_academic_refs(academic_refs or [])

    if not evidence_level:
        if sources and academic_refs:
            evidence_level = "hybrid_verified"
        elif sources:
            evidence_level = "archive_verified"
        elif academic_refs:
            evidence_level = "academic_general"
        else:
            evidence_level = "none"

    if not sources and not academic_refs and evidence_level == "none":
        return

    st.divider()
    st.markdown(f"**📚 {t('references_section_title', display_lang)}**")

    if sources:
        st.caption(f"🏛️ {t('uploaded_sources_heading', display_lang)}")
        for idx, src in enumerate(sources, start=1):
            p = _format_source_citation_parts(src, display_lang, idx)
            author_html = ""
            if p["author"] and p["year"]:
                author_html = f'{html.escape(p["author"])} ({html.escape(p["year"])}) · '
            elif p["author"]:
                author_html = f'{html.escape(p["author"])} · '
            elif p["year"]:
                author_html = f'({html.escape(p["year"])}) · '

            loc_html = f' · 📍 {html.escape(p["loc_text"])}' if p["loc_text"] else ""
            sec_html = f' · 📁 {html.escape(p["sec_name"])}' if p["sec_name"] else ""
            link_html = ""
            if _is_valid_http_url(p["source_url"]):
                link_html = (
                    f'<a class="ref-link-btn" href="{html.escape(p["source_url"], quote=True)}" '
                    f'target="_blank" rel="noopener noreferrer">🔗 {html.escape(t("open_source_link", display_lang))}</a>'
                )

            card_html = (
                f'<div class="source-card">'
                f'<span class="ref-code-k">{html.escape(p["ref_code"])}</span>'
                f'{author_html}<strong><em>{html.escape(p["title"])}</em></strong>'
                f'{loc_html}{sec_html}'
                f'<span class="ref-meta-pill">{html.escape(p["src_type_label"])}</span>'
                f'{link_html}'
                f'</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)

            if p["excerpt"] or p["full_content"]:
                with st.expander(f'🔎 [{p["ref_code"]}] {t("view_excerpt_label", display_lang)}', expanded=False):
                    if p["excerpt"]:
                        st.markdown(f'> "{p["excerpt"]}"')
                    if p["full_content"] and len(p["full_content"]) > len(p["excerpt"]) + 20:
                        full_html = (
                            f'<details class="full-passage-details">'
                            f'<summary>📖 {html.escape(t("view_full_passage", display_lang))}</summary>'
                            f'<div class="full-passage-body">{html.escape(p["full_content"])}</div>'
                            f'</details>'
                        )
                        st.markdown(full_html, unsafe_allow_html=True)
                    meta_footer = []
                    if src.get("filename"):
                        meta_footer.append(f'📄 {src["filename"]}')
                    if p["loc_text"]:
                        meta_footer.append(f'📍 {p["loc_text"]}')
                    if meta_footer:
                        st.caption("  |  ".join(meta_footer))

    if academic_refs:
        st.caption(f"🎓 {t('academic_refs_heading', display_lang)}")
        for idx, ref in enumerate(academic_refs, start=1):
            code = (ref.get("ref_code") or ref.get("code") or f"A{idx}").strip()
            title = (ref.get("title") or "").strip()
            cat_key = (ref.get("category") or "general_academic").strip()
            cat_lbl = t(f"ref_cat_{cat_key}", display_lang)
            note = (ref.get("note") or "").strip()
            url = (ref.get("url") or "").strip()
            url_label = (ref.get("url_label") or t("open_source_link", display_lang)).strip()

            link_html = ""
            if _is_valid_http_url(url):
                link_html = (
                    f'<a class="ref-link-btn" href="{html.escape(url, quote=True)}" '
                    f'target="_blank" rel="noopener noreferrer">🔗 {html.escape(url_label)} ↗</a>'
                )

            note_html = f'<br><span style="color:#475569;font-size:0.92em;">{html.escape(note)}</span>' if note else ""
            ref_html = (
                f'<div class="academic-ref-card">'
                f'<span class="ref-code-a">{html.escape(code)}</span>'
                f'<strong>{html.escape(title)}</strong>'
                f'<span class="ref-meta-pill">{html.escape(cat_lbl)}</span>'
                f'{link_html}'
                f'{note_html}'
                f'</div>'
            )
            st.markdown(ref_html, unsafe_allow_html=True)

    copy_text = _build_copyable_bibliography(sources, academic_refs, display_lang)
    if copy_text:
        with st.expander(f'📋 {t("copy_citation_label", display_lang)}', expanded=False):
            st.code(copy_text, language=None)

    note_key_map = {
        "archive_verified": "methodology_note_archive",
        "hybrid_verified": "methodology_note_hybrid",
        "academic_general": "methodology_note_academic",
    }
    note_key = note_key_map.get(evidence_level)
    if note_key:
        st.markdown(
            f'<div class="methodology-note">ℹ️ {html.escape(t(note_key, display_lang))}</div>',
            unsafe_allow_html=True,
        )


def render_sources(sources: list[dict], display_lang: str) -> None:
    render_citations_panel(sources, [], None, display_lang)


def render_answer_badge(result: dict, display_lang: str) -> None:
    if not result.get("found"):
        return
    badges: list[str] = []
    ev = result.get("evidence_level")
    if ev == "archive_verified" or (not ev and not result.get("used_general_knowledge")):
        badges.append(f'<span class="badge-approved">🏛️ {html.escape(t("badge_archive_verified", display_lang))}</span>')
    elif ev == "hybrid_verified" or (not ev and result.get("used_general_knowledge") and result.get("sources")):
        badges.append(f'<span class="badge-enriched">🎓 {html.escape(t("badge_hybrid_verified", display_lang))}</span>')
    else:
        badges.append(f'<span class="badge-ai">🎓 {html.escape(t("badge_academic_general", display_lang))}</span>')

    if result.get("from_approved_faq"):
        badges.append(f'<span class="badge-approved">✓ {html.escape(t("badge_approved_faq", display_lang))}</span>')
    elif result.get("from_qa_cache"):
        badges.append(f'<span class="badge-consistent">🔒 {html.escape(t("badge_qa_cached", display_lang))}</span>')

    st.markdown("".join(badges), unsafe_allow_html=True)


# ---------------- ÜST MENÜ VE DİL SEÇİCİ ----------------

lang = st.session_state.lang
top_col1, top_col2, top_col3 = st.columns([5, 3, 2])

with top_col1:
    st.markdown(f"### 🏫 {t('app_title', lang)}")
    st.caption(t("app_subtitle", lang))

with top_col2:
    selected_lang = st.radio(
        "Language",
        options=list(LANGUAGES.keys()),
        format_func=lambda code: LANGUAGES[code],
        index=list(LANGUAGES.keys()).index(lang),
        horizontal=True,
        label_visibility="collapsed",
    )
    if selected_lang != st.session_state.lang:
        st.session_state.lang = selected_lang
        st.rerun()

with top_col3:
    if HIDE_ADMIN_PANEL:
        if st.button(t("nav_home", lang), use_container_width=True):
            st.session_state.page = "home"
            st.session_state.active_section_id = None
            st.session_state.selected_card_id = None
            st.rerun()
    else:
        nav_c1, nav_c2 = st.columns(2)
        with nav_c1:
            if st.button(t("nav_home", lang), use_container_width=True):
                st.session_state.page = "home"
                st.session_state.active_section_id = None
                st.session_state.selected_card_id = None
                st.rerun()
        with nav_c2:
            if st.button("🔐 " + t("nav_admin", lang), use_container_width=True):
                st.session_state.page = "admin"
                st.rerun()

st.divider()


# ---------------- SAYFA 1: ANA SAYFA ----------------

def render_home_page() -> None:
    st.subheader(f"💬 {t('ask_global_heading', lang)}")
    with st.form("global_qa_form", clear_on_submit=False):
        q_text = st.text_input(
            "question",
            placeholder=t("question_placeholder", lang),
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(t("ask_button", lang), type="primary")

    if submitted and q_text.strip():
        with st.spinner(t("searching", lang)):
            try:
                res = rag.answer_question(q_text.strip(), ui_lang=lang, section_id=None)
                st.session_state["last_global_qa"] = {"question": q_text.strip(), "result": res}
            except Exception as exc:
                st.error(f"{t('error_prefix', lang)}: {exc}")

    last_global = st.session_state.get("last_global_qa")
    if last_global and last_global.get("result"):
        result = last_global["result"]
        ans_lang = result["language"]
        st.markdown(f"#### {t('answer_heading', ans_lang)}")
        with st.container(border=True):
            render_answer_badge(result, ans_lang)
            st.markdown(result["answer"])
            if result["found"]:
                render_citations_panel(
                    result.get("sources"),
                    result.get("academic_references"),
                    result.get("evidence_level"),
                    ans_lang,
                )
            if not result.get("from_approved_faq") and st.button(
                t("regenerate_answer_btn", ans_lang),
                key="regen_global_qa_btn",
            ):
                with st.spinner(t("searching", lang)):
                    try:
                        fresh = rag.answer_question(
                            last_global["question"],
                            ui_lang=lang,
                            section_id=None,
                            force_refresh=True,
                        )
                        st.session_state["last_global_qa"] = {
                            "question": last_global["question"],
                            "result": fresh,
                        }
                        st.rerun()
                    except Exception as exc:
                        st.error(f"{t('error_prefix', lang)}: {exc}")

    st.divider()

    st.subheader(f"📚 {t('sections_heading', lang)}")
    sections = db.get_all_sections()
    if not sections:
        st.info(t("no_sections_yet", lang))
        return

    cols = st.columns(2)
    for idx, sec in enumerate(sections):
        with cols[idx % 2]:
            with st.container(border=True):
                sec_name = get_localized(sec, "name", lang)
                sec_desc = get_localized(sec, "desc", lang)
                st.markdown(f"#### {sec['icon']} {sec_name}")
                if sec_desc:
                    st.write(sec_desc)
                st.caption(
                    f"📄 {t('docs_count', lang, count=sec['doc_count'])}  •  "
                    f"💡 {t('cards_count', lang, count=sec['card_count'])}"
                )
                if st.button(
                    t("open_section", lang),
                    key=f"open_sec_{sec['id']}",
                    use_container_width=True,
                ):
                    st.session_state.page = "section"
                    st.session_state.active_section_id = sec["id"]
                    st.session_state.selected_card_id = None
                    st.rerun()


# ---------------- SAYFA 2: BÖLÜM DETAY SAYFASI ----------------

def render_section_page() -> None:
    sec_id = st.session_state.active_section_id
    section = db.get_section(sec_id) if sec_id else None
    if not section:
        st.session_state.page = "home"
        st.rerun()
        return

    if st.button(t("back_home", lang)):
        st.session_state.page = "home"
        st.session_state.active_section_id = None
        st.session_state.selected_card_id = None
        st.rerun()

    sec_name = get_localized(section, "name", lang)
    sec_desc = get_localized(section, "desc", lang)
    st.header(f"{section['icon']} {sec_name}")
    if sec_desc:
        st.write(sec_desc)

    st.subheader(f"💡 {t('faq_heading', lang)}")
    cards = db.get_faq_cards(section_id=sec_id)
    if not cards:
        st.info(t("no_faq_cards", lang))
    else:
        card_cols = st.columns(3)
        for idx, card in enumerate(cards):
            with card_cols[idx % 3]:
                title = get_localized(card, "title", lang)
                is_selected = st.session_state.selected_card_id == card["id"]
                btn_type = "primary" if is_selected else "secondary"
                if st.button(title, key=f"faq_btn_{card['id']}", use_container_width=True, type=btn_type):
                    st.session_state.selected_card_id = card["id"]
                    st.rerun()

        if st.session_state.selected_card_id:
            selected_card = db.get_faq_card(st.session_state.selected_card_id)
            if selected_card and selected_card["section_id"] == sec_id:
                card_title = get_localized(selected_card, "title", lang)
                fixed_ans = (selected_card.get(f"fixed_answer_{lang}") or "").strip()
                fixed_sources = _safe_json_list(selected_card.get(f"fixed_sources_{lang}"))
                fixed_arefs = _safe_json_list(selected_card.get(f"fixed_academic_refs_{lang}"))
                cached_ans = (selected_card.get(f"cached_answer_{lang}") or "").strip()
                cached_sources = _safe_json_list(selected_card.get(f"cached_sources_{lang}"))
                cached_arefs = _safe_json_list(selected_card.get(f"cached_academic_refs_{lang}"))

                with st.container(border=True):
                    st.markdown(f"#### 📌 {card_title}")
                    if fixed_ans:
                        st.markdown(
                            f'<span class="badge-approved">✓ {html.escape(t("badge_approved", lang))}</span>',
                            unsafe_allow_html=True,
                        )
                        st.markdown(fixed_ans)
                        if fixed_sources or fixed_arefs:
                            render_citations_panel(fixed_sources, fixed_arefs, None, lang)
                    elif cached_ans:
                        st.markdown(
                            f'<span class="badge-ai">⚡ {html.escape(t("badge_cached", lang))}</span>',
                            unsafe_allow_html=True,
                        )
                        st.markdown(cached_ans)
                        render_citations_panel(cached_sources, cached_arefs, None, lang)
                    else:
                        card_question = get_localized(selected_card, "question", lang) or card_title
                        with st.spinner(t("searching", lang)):
                            try:
                                res = rag.answer_question(card_question, ui_lang=lang, section_id=sec_id)
                                if res["found"]:
                                    db.save_faq_cache(
                                        selected_card["id"],
                                        lang,
                                        res["answer"],
                                        res.get("sources", []),
                                        res.get("academic_references", []),
                                    )
                                    render_answer_badge(res, lang)
                                    if res.get("scope") == "global_fallback":
                                        st.info(t("fallback_notice", lang))
                                    st.markdown(res["answer"])
                                    render_citations_panel(
                                        res.get("sources"),
                                        res.get("academic_references"),
                                        res.get("evidence_level"),
                                        lang,
                                    )
                                else:
                                    st.warning(res["answer"])
                            except Exception as exc:
                                st.error(f"{t('error_prefix', lang)}: {exc}")

    st.divider()

    st.subheader(f"🔍 {t('ask_section_heading', lang)}")
    with st.form(f"section_qa_form_{sec_id}", clear_on_submit=False):
        sec_q = st.text_input(
            "sec_question",
            placeholder=t("question_placeholder", lang),
            label_visibility="collapsed",
        )
        sec_submit = st.form_submit_button(t("ask_button", lang), type="primary")

    sec_state_key = f"last_section_qa_{sec_id}"
    if sec_submit and sec_q.strip():
        with st.spinner(t("searching", lang)):
            try:
                res = rag.answer_question(sec_q.strip(), ui_lang=lang, section_id=sec_id)
                st.session_state[sec_state_key] = {"question": sec_q.strip(), "result": res}
            except Exception as exc:
                st.error(f"{t('error_prefix', lang)}: {exc}")

    last_sec = st.session_state.get(sec_state_key)
    if last_sec and last_sec.get("result"):
        res = last_sec["result"]
        ans_lang = res["language"]
        st.markdown(f"#### {t('answer_heading', ans_lang)}")
        with st.container(border=True):
            if res.get("scope") == "global_fallback":
                st.info(t("fallback_notice", ans_lang))
            render_answer_badge(res, ans_lang)
            st.markdown(res["answer"])
            if res["found"]:
                render_citations_panel(
                    res.get("sources"),
                    res.get("academic_references"),
                    res.get("evidence_level"),
                    ans_lang,
                )
            if not res.get("from_approved_faq") and st.button(
                t("regenerate_answer_btn", ans_lang),
                key=f"regen_sec_qa_btn_{sec_id}",
            ):
                with st.spinner(t("searching", lang)):
                    try:
                        fresh = rag.answer_question(
                            last_sec["question"],
                            ui_lang=lang,
                            section_id=sec_id,
                            force_refresh=True,
                        )
                        st.session_state[sec_state_key] = {
                            "question": last_sec["question"],
                            "result": fresh,
                        }
                        st.rerun()
                    except Exception as exc:
                        st.error(f"{t('error_prefix', lang)}: {exc}")


# ---------------- YÖNETİM PANELİ: İÇERİK UZMANI SEKMESİ ----------------

def render_expert_tab(sections: list[dict], section_options: dict[int, str]) -> None:
    st.subheader(f"🤖 {t('expert_title', lang)}")
    st.caption(t("expert_subtitle", lang))

    mode_keys = ["faq", "section", "audit", "doc"]
    mode_labels = {
        "faq": t("expert_mode_faq", lang),
        "section": t("expert_mode_section", lang),
        "audit": t("expert_mode_audit", lang),
        "doc": t("expert_mode_doc", lang),
    }

    selected_mode = st.radio(
        t("expert_mode_label", lang),
        options=mode_keys,
        format_func=lambda m: mode_labels[m],
        horizontal=False,
    )
    st.divider()

    # -------- MOD 1: YENİ FAQ KARTI ÜRET VE EKLE --------
    if selected_mode == "faq":
        if not sections:
            st.warning("Önce 'Bölüm Yönetimi' sekmesinden bir bölüm ekleyin.")
            return

        with st.form("expert_faq_gen_form"):
            target_sec_id = st.selectbox(
                t("select_section", lang),
                options=list(section_options.keys()),
                format_func=lambda sid: section_options[sid],
            )
            topic = st.text_input(
                "Konu / Soru Fikri",
                placeholder="Örn: Lise öğrencilerinin çok günlük okul gezilerinde konaklama ve yemek hassasiyetleri",
            )
            extra = st.text_input(
                "Ek Talimat (isteğe bağlı)",
                placeholder="Örn: Maliki ve Hanefi farkını kısaca belirt, 150 kelimeyi geçmesin",
            )
            use_sources = st.checkbox(
                "Uygulamadaki yüklü kaynaklardan da yararlan (varsa)",
                value=True,
            )
            gen_btn = st.form_submit_button("✨ 3 Dilde Kart Taslağı Oluştur", type="primary")

        if gen_btn:
            if not topic.strip():
                st.warning("Lütfen bir konu yazın.")
            else:
                with st.spinner(t("expert_working", lang)):
                    try:
                        draft = expert.generate_faq_card_draft(
                            topic=topic.strip(),
                            section_name=section_options[target_sec_id],
                            section_id=target_sec_id,
                            use_uploaded_sources=use_sources,
                            ui_lang=lang,
                            extra_instructions=extra,
                        )
                        draft["section_id"] = target_sec_id
                        st.session_state["expert_faq_draft"] = draft
                    except Exception as exc:
                        st.error(f"{t('error_prefix', lang)}: {exc}")

        draft = st.session_state.get("expert_faq_draft")
        if draft:
            st.info(f"**🎓 Uzman Notu:** {draft.get('expert_note', '')}")
            if draft.get("used_sources_context"):
                st.caption("✓ Yüklü kaynaklarınızdaki ilgili bölümler dikkate alındı.")
            with st.form("expert_faq_save_form"):
                save_sec_id = st.selectbox(
                    t("select_section", lang),
                    options=list(section_options.keys()),
                    index=list(section_options.keys()).index(draft["section_id"])
                    if draft["section_id"] in section_options
                    else 0,
                    format_func=lambda sid: section_options[sid],
                )
                c1, c2, c3 = st.columns(3)
                with c1:
                    t_tr = st.text_input("Başlık (TR)", value=draft["title_tr"])
                    q_tr = st.text_input("Arama Sorusu (TR)", value=draft["question_tr"])
                    a_tr = st.text_area("Onaylı Cevap (TR)", value=draft["fixed_answer_tr"], height=200)
                with c2:
                    t_nl = st.text_input("Titel (NL)", value=draft["title_nl"])
                    q_nl = st.text_input("Zoekvraag (NL)", value=draft["question_nl"])
                    a_nl = st.text_area("Vast antwoord (NL)", value=draft["fixed_answer_nl"], height=200)
                with c3:
                    t_fr = st.text_input("Titre (FR)", value=draft["title_fr"])
                    q_fr = st.text_input("Question (FR)", value=draft["question_fr"])
                    a_fr = st.text_area("Réponse fixe (FR)", value=draft["fixed_answer_fr"], height=200)

                s_c1, s_c2 = st.columns(2)
                with s_c1:
                    save_card_btn = st.form_submit_button("✅ Bu Kartı Doğrudan Uygulamaya Kaydet", type="primary")
                with s_c2:
                    discard_btn = st.form_submit_button("🗑️ Taslağı Temizle")

            if save_card_btn:
                db.create_faq_card(save_sec_id, t_tr, t_nl, t_fr, q_tr, q_nl, q_fr, a_tr, a_nl, a_fr)
                st.session_state.pop("expert_faq_draft", None)
                st.success(t("saved_success", lang))
                st.rerun()
            elif discard_btn:
                st.session_state.pop("expert_faq_draft", None)
                st.rerun()

    # -------- MOD 2: YENİ BÖLÜM + BAŞLANGIÇ KARTLARI TASARLA --------
    elif selected_mode == "section":
        with st.form("expert_sec_gen_form"):
            theme_idea = st.text_input(
                "Yeni Bölüm Fikri",
                placeholder="Örn: Dini Bayramlar ve Özel Günler (Ramazan Bayramı, Kurban Bayramı, izinler)",
            )
            card_count = st.slider("Bu bölümle birlikte kaç adet başlangıç kartı hazırlansın?", 1, 5, 3)
            extra = st.text_input("Ek Talimat (isteğe bağlı)", placeholder="Örn: Flaman okul takvimi ve devamsızlık konusuna değin")
            gen_sec_btn = st.form_submit_button("✨ Bölüm ve Kart Taslağı Oluştur", type="primary")

        if gen_sec_btn:
            if not theme_idea.strip():
                st.warning("Lütfen bir bölüm fikri yazın.")
            else:
                with st.spinner(t("expert_working", lang)):
                    try:
                        st.session_state["expert_sec_draft"] = expert.generate_section_draft(
                            theme_idea=theme_idea.strip(),
                            card_count=card_count,
                            ui_lang=lang,
                            extra_instructions=extra,
                        )
                    except Exception as exc:
                        st.error(f"{t('error_prefix', lang)}: {exc}")

        sec_draft = st.session_state.get("expert_sec_draft")
        if sec_draft:
            st.info(f"**🎓 Uzman Notu:** {sec_draft.get('expert_note', '')}")
            with st.form("expert_sec_save_form"):
                e_icon = st.text_input("Simge (Emoji)", value=sec_draft["icon"])
                sc1, sc2, sc3 = st.columns(3)
                with sc1:
                    sn_tr = st.text_input("Bölüm Adı (TR)", value=sec_draft["name_tr"])
                    sd_tr = st.text_area("Açıklama (TR)", value=sec_draft["desc_tr"], height=70)
                with sc2:
                    sn_nl = st.text_input("Thema (NL)", value=sec_draft["name_nl"])
                    sd_nl = st.text_area("Beschrijving (NL)", value=sec_draft["desc_nl"], height=70)
                with sc3:
                    sn_fr = st.text_input("Thème (FR)", value=sec_draft["name_fr"])
                    sd_fr = st.text_area("Description (FR)", value=sec_draft["desc_fr"], height=70)

                include_cards = st.checkbox(
                    f"Önerilen {len(sec_draft.get('cards', []))} başlangıç kartını da bu bölümle birlikte kaydet",
                    value=True,
                )
                for idx, c in enumerate(sec_draft.get("cards", []), start=1):
                    with st.expander(f"Önerilen Kart {idx}: {c['title_tr']} / {c['title_nl']}"):
                        st.markdown(f"**TR:** {c['fixed_answer_tr']}")
                        st.markdown(f"**NL:** {c['fixed_answer_nl']}")
                        st.markdown(f"**FR:** {c['fixed_answer_fr']}")

                b1, b2 = st.columns(2)
                with b1:
                    save_sec_btn = st.form_submit_button("✅ Bölümü Doğrudan Uygulamaya Ekle", type="primary")
                with b2:
                    clr_sec_btn = st.form_submit_button("🗑️ Taslağı Temizle")

            if save_sec_btn:
                new_sec_id = db.create_section(e_icon, sn_tr, sn_nl, sn_fr, sd_tr, sd_nl, sd_fr)
                if include_cards:
                    for c in sec_draft.get("cards", []):
                        db.create_faq_card(
                            new_sec_id,
                            c["title_tr"],
                            c["title_nl"],
                            c["title_fr"],
                            c["question_tr"],
                            c["question_nl"],
                            c["question_fr"],
                            c["fixed_answer_tr"],
                            c["fixed_answer_nl"],
                            c["fixed_answer_fr"],
                        )
                st.session_state.pop("expert_sec_draft", None)
                st.success(t("saved_success", lang))
                st.rerun()
            elif clr_sec_btn:
                st.session_state.pop("expert_sec_draft", None)
                st.rerun()

    # -------- MOD 3: MEVCUT KARTI DENETLE VE GÜNCELLE --------
    elif selected_mode == "audit":
        all_cards = db.get_faq_cards()
        if not all_cards:
            st.info("Denetlenecek mevcut kart bulunmuyor.")
            return

        card_map = {c["id"]: c for c in all_cards}
        card_labels = {
            c["id"]: f"[{get_localized(c, 'section_name', lang)}] {get_localized(c, 'title', lang)}"
            for c in all_cards
        }

        with st.form("expert_audit_form"):
            sel_card_id = st.selectbox(
                "Denetlenecek / Güncellenecek Kartı Seçin",
                options=list(card_map.keys()),
                format_func=lambda cid: card_labels[cid],
            )
            audit_instr = st.text_input(
                "Özel Güncelleme Talebi (boş bırakırsanız genel ilahiyat ve pedagoji denetimi yapar)",
                placeholder="Örn: Cevabı daha kısa yap ve lise yüzme dersi örneği ekle",
            )
            use_src_audit = st.checkbox("Yüklü kaynaklarla da karşılaştır", value=True)
            run_audit_btn = st.form_submit_button("🔍 Kartı Denetle ve Güncelleme Öner", type="primary")

        if run_audit_btn:
            chosen_card = card_map[sel_card_id]
            sec_label = get_localized(chosen_card, "section_name", lang)
            with st.spinner(t("expert_working", lang)):
                try:
                    audit_res = expert.audit_and_improve_card(
                        card=chosen_card,
                        section_name=sec_label,
                        user_instruction=audit_instr,
                        use_uploaded_sources=use_src_audit,
                        ui_lang=lang,
                    )
                    audit_res["card_id"] = chosen_card["id"]
                    audit_res["section_id"] = chosen_card["section_id"]
                    st.session_state["expert_audit_draft"] = audit_res
                except Exception as exc:
                    st.error(f"{t('error_prefix', lang)}: {exc}")

        audit_draft = st.session_state.get("expert_audit_draft")
        if audit_draft:
            st.warning(f"**📋 Teolojik ve Pedagojik Denetim Raporu:**\n\n{audit_draft['audit_summary']}")
            with st.form("expert_audit_save_form"):
                ac1, ac2, ac3 = st.columns(3)
                with ac1:
                    ut_tr = st.text_input("Başlık (TR)", value=audit_draft["title_tr"])
                    uq_tr = st.text_input("Soru (TR)", value=audit_draft["question_tr"])
                    ua_tr = st.text_area("Güncel Onaylı Cevap (TR)", value=audit_draft["fixed_answer_tr"], height=210)
                with ac2:
                    ut_nl = st.text_input("Titel (NL)", value=audit_draft["title_nl"])
                    uq_nl = st.text_input("Vraag (NL)", value=audit_draft["question_nl"])
                    ua_nl = st.text_area("Bijgewerkt antwoord (NL)", value=audit_draft["fixed_answer_nl"], height=210)
                with ac3:
                    ut_fr = st.text_input("Titre (FR)", value=audit_draft["title_fr"])
                    uq_fr = st.text_input("Question (FR)", value=audit_draft["question_fr"])
                    ua_fr = st.text_area("Réponse mise à jour (FR)", value=audit_draft["fixed_answer_fr"], height=210)

                b1, b2 = st.columns(2)
                with b1:
                    apply_upd_btn = st.form_submit_button("✅ Kartı Doğrudan Güncelle ve Onayla", type="primary")
                with b2:
                    cancel_upd_btn = st.form_submit_button("🗑️ İptal")

            if apply_upd_btn:
                db.update_faq_card(
                    audit_draft["card_id"],
                    audit_draft["section_id"],
                    ut_tr,
                    ut_nl,
                    ut_fr,
                    uq_tr,
                    uq_nl,
                    uq_fr,
                    ua_tr,
                    ua_nl,
                    ua_fr,
                )
                db.clear_faq_cache(audit_draft["card_id"])
                st.session_state.pop("expert_audit_draft", None)
                st.success(t("saved_success", lang))
                st.rerun()
            elif cancel_upd_btn:
                st.session_state.pop("expert_audit_draft", None)
                st.rerun()

    # -------- MOD 4: YENİ KAYNAK REHBERİ YAZ VE KAYNAKLARA EKLE --------
    elif selected_mode == "doc":
        if not sections:
            st.warning("Önce 'Bölüm Yönetimi' sekmesinden bir bölüm ekleyin.")
            return

        doc_lang_choices = {"tr": "Türkçe", "nl": "Nederlands", "fr": "Français", "en": "English"}
        with st.form("expert_doc_gen_form"):
            doc_sec_id = st.selectbox(
                t("select_section", lang),
                options=list(section_options.keys()),
                format_func=lambda sid: section_options[sid],
            )
            doc_lang = st.selectbox(
                "Doküman Hangi Dilde Yazılsın?",
                options=list(doc_lang_choices.keys()),
                format_func=lambda code: doc_lang_choices[code],
            )
            doc_topic = st.text_input(
                "Kaynak Dokümanın Konusu",
                placeholder="Örn: Flaman liselerinde Ramazan, sınav haftası, beden eğitimi ve öğretmenler için pratik rehber",
            )
            doc_extra = st.text_input("Ek Talimat (isteğe bağlı)", placeholder="Örn: Veli iletişimi için örnek cümleler de ekle")
            gen_doc_btn = st.form_submit_button("✨ Kaynak Rehber Metni Oluştur", type="primary")

        if gen_doc_btn:
            if not doc_topic.strip():
                st.warning("Lütfen doküman konusunu yazın.")
            else:
                with st.spinner(t("expert_working", lang)):
                    try:
                        d_draft = expert.generate_source_document_draft(
                            topic=doc_topic.strip(),
                            section_name=section_options[doc_sec_id],
                            doc_lang=doc_lang,
                            ui_lang=lang,
                            extra_instructions=doc_extra,
                        )
                        d_draft["section_id"] = doc_sec_id
                        d_draft["doc_lang"] = doc_lang
                        st.session_state["expert_doc_draft"] = d_draft
                    except Exception as exc:
                        st.error(f"{t('error_prefix', lang)}: {exc}")

        doc_draft = st.session_state.get("expert_doc_draft")
        if doc_draft:
            st.info(f"**🎓 Uzman Notu:** {doc_draft.get('expert_note', '')}")
            with st.form("expert_doc_save_form"):
                d_filename = st.text_input("Kaynak Dosya Adı", value=doc_draft["suggested_filename"])
                d_text = st.text_area("Doküman İçeriği (kaydetmeden önce düzenleyebilirsiniz)", value=doc_draft["document_text"], height=350)
                b1, b2 = st.columns(2)
                with b1:
                    save_doc_btn = st.form_submit_button("✅ İşle ve Uygulama Kaynaklarına Doğrudan Ekle", type="primary")
                with b2:
                    clr_doc_btn = st.form_submit_button("🗑️ Taslağı Temizle")

            st.download_button(
                "⬇️ Bu Rehberi Bilgisayarıma .TXT Olarak İndir",
                data=doc_draft["document_text"].encode("utf-8"),
                file_name=doc_draft["suggested_filename"],
                mime="text/plain",
            )

            if save_doc_btn:
                if not d_text.strip():
                    st.error("Metin boş olamaz.")
                else:
                    progress_bar = st.progress(0)
                    status_box = st.empty()
                    status_box.info(t("upload_processing", lang))

                    def on_doc_progress(done: int, total: int, wait_sec: int | None) -> None:
                        pct = int((done / total) * 100) if total > 0 else 0
                        progress_bar.progress(min(max(pct, 0), 100))
                        if wait_sec is not None:
                            status_box.warning(t("upload_wait_quota", lang, sec=wait_sec, done=done, total=total))
                        else:
                            status_box.info(t("upload_progress", lang, done=done, total=total))

                    try:
                        fname_clean = d_filename.strip() or "uzman_rehber.txt"
                        if not fname_clean.lower().endswith(".txt"):
                            fname_clean += ".txt"
                        res = fsync.ingest_file_resumable(
                            filename=fname_clean,
                            raw_bytes=d_text.encode("utf-8"),
                            section_id=doc_draft["section_id"],
                            language=doc_draft["doc_lang"],
                            progress_callback=on_doc_progress,
                        )
                        st.session_state.pop("expert_doc_draft", None)
                        progress_bar.progress(100)
                        status_box.empty()
                        st.success(t("upload_success", lang, filename=fname_clean, chunks=res["total_chunks"]))
                        st.rerun()
                    except Exception as exc:
                        progress_bar.empty()
                        status_box.empty()
                        st.error(f"{t('error_prefix', lang)}: {exc}")
            elif clr_doc_btn:
                st.session_state.pop("expert_doc_draft", None)
                st.rerun()


# ---------------- SAYFA 3: YÖNETİM PANELİ ----------------

def render_admin_page() -> None:
    admin_password = os.getenv("ADMIN_PASSWORD", "admin123")

    if not st.session_state.is_admin:
        st.subheader(f"🔐 {t('admin_login_title', lang)}")
        with st.form("admin_login_form"):
            pwd = st.text_input(t("admin_password_label", lang), type="password")
            login_btn = st.form_submit_button(t("admin_login_btn", lang), type="primary")
        if login_btn:
            if pwd == admin_password:
                st.session_state.is_admin = True
                st.rerun()
            else:
                st.error(t("admin_wrong_password", lang))
        return

    head_c1, head_c2 = st.columns([8, 2])
    with head_c1:
        st.header(f"⚙️ {t('nav_admin', lang)}")
    with head_c2:
        if st.button(t("admin_logout_btn", lang), use_container_width=True):
            st.session_state.is_admin = False
            st.rerun()

    if IS_CLOUD_ENV:
        st.info(t("cloud_env_notice", lang))

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            f"📄 {t('tab_sources', lang)}",
            f"📚 {t('tab_sections', lang)}",
            f"💡 {t('tab_faqs', lang)}",
            f"🤖 {t('tab_expert', lang)}",
            f"🔑 {t('tab_settings', lang)}",
        ]
    )

    sections = db.get_all_sections()
    section_options = {s["id"]: f"{s['icon']} {get_localized(s, 'name', lang)}" for s in sections}

    # --- TAB 1: KAYNAK YÖNETİMİ ---
    with tab1:
        fsync.ensure_section_folders()

        # 1) KLASÖRE AT - TOPLU TARA (ÖNERİLEN)
        st.subheader(t("folder_heading", lang))
        st.caption(t("folder_desc", lang))
        st.code(fsync.KAYNAKLAR_DIR, language=None)

        fb1, fb2 = st.columns(2)
        with fb1:
            if st.button(t("folder_open_btn", lang), use_container_width=True):
                if not fsync.open_kaynaklar_folder():
                    st.info(f"📁 {fsync.KAYNAKLAR_DIR}")
        with fb2:
            if st.button(t("folder_refresh_btn", lang), use_container_width=True):
                st.rerun()

        if not sections:
            st.warning(t("faq_add_sec_first", lang))
        else:
            default_root_sec = st.selectbox(
                t("folder_default_sec_label", lang),
                options=list(section_options.keys()),
                format_func=lambda sid: section_options[sid],
                key="folder_default_sec",
            )
            scanned_items = fsync.scan_kaynaklar_folder(default_section_id=default_root_sec)
            new_items = [x for x in scanned_items if x["status"] == "new"]
            partial_items = [x for x in scanned_items if x["status"] == "in_progress"]
            ready_items = [x for x in scanned_items if x["status"] == "ready"]

            m1, m2, m3 = st.columns(3)
            m1.metric(f"🆕 {t('folder_stat_new', lang)}", len(new_items))
            m2.metric(f"⏳ {t('folder_stat_partial', lang)}", len(partial_items))
            m3.metric(f"✅ {t('folder_stat_ready', lang)}", len(ready_items))

            if not scanned_items:
                st.info(t("folder_empty", lang))
            else:
                with st.expander(
                    t("folder_files_found", lang, count=len(scanned_items)),
                    expanded=bool(new_items or partial_items),
                ):
                    chunks_word = t("folder_chunks_word", lang)
                    for item in scanned_items:
                        sec_name_loc = get_localized(item, "section_name", lang)
                        if item["status"] == "ready":
                            badge = f"✅ {t('doc_status_ready', lang)} ({item['done_chunks']} {chunks_word})"
                        elif item["status"] == "in_progress":
                            badge = t(
                                "folder_badge_partial_resume",
                                lang,
                                done=item["done_chunks"],
                                total=item["total_chunks"],
                            )
                        else:
                            badge = t("folder_badge_new", lang)
                        st.markdown(f"- **{item['rel_path']}** ({item['size_kb']} KB) → 📁 *{sec_name_loc}* | {badge}")

                pending_queue = partial_items + new_items
                if not pending_queue:
                    st.success(t("folder_all_synced", lang))
                else:
                    if st.button(
                        f"{t('folder_scan_btn', lang)} ({len(pending_queue)})",
                        type="primary",
                        use_container_width=True,
                    ):
                        overall_bar = st.progress(0)
                        file_bar = st.progress(0)
                        status_box = st.empty()
                        ok_files = 0
                        failed_files: list[str] = []

                        for f_idx, item in enumerate(pending_queue, start=1):
                            status_box.info(
                                f"📄 [{f_idx}/{len(pending_queue)}] **{item['filename']}** ..."
                            )
                            file_bar.progress(0)

                            def on_file_progress(done: int, total: int, wait_sec: int | None) -> None:
                                pct = int((done / total) * 100) if total > 0 else 0
                                file_bar.progress(min(max(pct, 0), 100))
                                prefix = f"📄 [{f_idx}/{len(pending_queue)}] {item['filename']} — "
                                if wait_sec is not None:
                                    status_box.warning(
                                        prefix + t("upload_wait_quota", lang, sec=wait_sec, done=done, total=total)
                                    )
                                else:
                                    status_box.info(
                                        prefix + t("upload_progress", lang, done=done, total=total)
                                    )

                            try:
                                with open(item["abs_path"], "rb") as fh:
                                    raw_b = fh.read()
                                fsync.ingest_file_resumable(
                                    filename=item["filename"],
                                    raw_bytes=raw_b,
                                    section_id=item["section_id"],
                                    language="auto",
                                    source_path=item["rel_path"],
                                    progress_callback=on_file_progress,
                                )
                                ok_files += 1
                            except Exception as exc:
                                failed_files.append(f"{item['filename']}: {exc}")

                            overall_bar.progress(int((f_idx / len(pending_queue)) * 100))

                        status_box.empty()
                        if ok_files > 0:
                            st.success(t("folder_synced_ok", lang, count=ok_files))
                        if failed_files:
                            st.error(t("folder_partial_error", lang) + "\n\n- " + "\n- ".join(failed_files))
                        else:
                            st.rerun()

            st.caption(t("folder_batch_tip", lang))

        # 2) KLASİK TEK DOSYA YÜKLEME (YEDEK)
        with st.expander(t("classic_upload_expander", lang), expanded=False):
            if not sections:
                st.warning(t("faq_add_sec_first", lang))
            else:
                with st.form("upload_doc_form"):
                    sel_sec_id = st.selectbox(
                        t("select_section", lang),
                        options=list(section_options.keys()),
                        format_func=lambda sid: section_options[sid],
                    )
                    doc_lang_opts = {"auto": t("doc_lang_auto", lang), **DOC_LANGUAGES}
                    sel_doc_lang = st.selectbox(
                        t("select_doc_lang", lang),
                        options=list(doc_lang_opts.keys()),
                        format_func=lambda code: doc_lang_opts[code],
                    )
                    uploaded_file = st.file_uploader(
                        t("upload_file_label", lang),
                        type=["pdf", "docx", "txt"],
                    )
                    upload_btn = st.form_submit_button(t("upload_btn", lang), type="primary")

                if upload_btn:
                    if not uploaded_file:
                        st.warning(t("select_file_warning", lang))
                    else:
                        progress_bar = st.progress(0)
                        status_box = st.empty()
                        status_box.info(t("upload_processing", lang))

                        def on_embed_progress(done: int, total: int, wait_sec: int | None) -> None:
                            pct = int((done / total) * 100) if total > 0 else 0
                            progress_bar.progress(min(max(pct, 0), 100))
                            if wait_sec is not None:
                                status_box.warning(
                                    t("upload_wait_quota", lang, sec=wait_sec, done=done, total=total)
                                )
                            else:
                                status_box.info(
                                    t("upload_progress", lang, done=done, total=total)
                                )

                        try:
                            raw_bytes = uploaded_file.read()
                            res = fsync.ingest_file_resumable(
                                filename=uploaded_file.name,
                                raw_bytes=raw_bytes,
                                section_id=sel_sec_id,
                                language=sel_doc_lang,
                                progress_callback=on_embed_progress,
                            )
                            progress_bar.progress(100)
                            status_box.empty()
                            st.success(
                                t("upload_success", lang, filename=uploaded_file.name, chunks=res["total_chunks"])
                            )
                            st.rerun()
                        except Exception as exc:
                            progress_bar.empty()
                            status_box.empty()
                            st.error(f"{t('error_prefix', lang)}: {exc}")

        st.divider()
        c_head, c_btn = st.columns([7, 3])
        with c_head:
            st.subheader(t("existing_docs", lang))
            st.caption(t("archive_version_label", lang, ver=db.get_archive_version()))
        with c_btn:
            if st.button(t("clear_all_cache_btn", lang), use_container_width=True):
                db.clear_faq_cache()
                db.clear_qa_cache()
                st.success(t("cache_cleared", lang))

        docs = db.get_documents()
        if not docs:
            st.info(t("no_docs", lang))
        else:
            chunks_word = t("folder_chunks_word", lang)
            for d in docs:
                with st.container(border=True):
                    dc1, dc2 = st.columns([8, 2])
                    with dc1:
                        sec_label = get_localized(d, "section_name", lang)
                        lang_label = DOC_LANGUAGES.get(d["language"], LANGUAGES.get(d["language"], d["language"]))
                        is_ready = (d.get("status") or "ready") == "ready"
                        status_txt = (
                            f"✅ {t('doc_status_ready', lang)}"
                            if is_ready
                            else f"⏳ {t('doc_status_partial', lang)} ({d['chunk_count']}/{d.get('total_chunks') or '?'})"
                        )
                        disp_title = (d.get("display_title") or "").strip()
                        author_org = (d.get("author_org") or "").strip()
                        pub_year = (d.get("pub_year") or "").strip()
                        source_url = (d.get("source_url") or "").strip()
                        src_type_key = (d.get("source_type") or "institution").strip()
                        if src_type_key not in SOURCE_TYPE_KEYS:
                            src_type_key = "institution"
                        src_type_lbl = t(f"src_type_{src_type_key}", lang)

                        header_title = disp_title if disp_title else d["filename"]
                        st.markdown(f"**📄 {header_title}**  &nbsp; `{status_txt}`")
                        meta_line = []
                        if disp_title and disp_title != d["filename"]:
                            meta_line.append(f"📎 {d['filename']}")
                        if author_org:
                            meta_line.append(f"✍️ {author_org}")
                        if pub_year:
                            meta_line.append(f"📅 {pub_year}")
                        meta_line.append(f"🏷️ {src_type_lbl}")
                        if _is_valid_http_url(source_url):
                            meta_line.append(f"🔗 [{t('open_source_link', lang)}]({source_url})")
                        st.caption("  •  ".join(meta_line))
                        st.caption(
                            f"📁 {sec_label}  •  🌐 {lang_label}  •  "
                            f"🧩 {d['chunk_count']} {chunks_word}  •  🕒 {d['uploaded_at']}"
                        )
                    with dc2:
                        if st.button(t("delete_btn", lang), key=f"del_doc_{d['id']}", use_container_width=True):
                            db.delete_document(d["id"])
                            st.success(t("deleted_success", lang))
                            st.rerun()

                    with st.expander(f"🏷️ {t('edit_metadata_btn', lang)}", expanded=False):
                        with st.form(f"meta_doc_form_{d['id']}"):
                            mc1, mc2 = st.columns(2)
                            with mc1:
                                m_title = st.text_input(
                                    t("meta_title_label", lang),
                                    value=disp_title or db.clean_filename_to_title(d["filename"]),
                                )
                                m_author = st.text_input(
                                    t("meta_author_label", lang),
                                    value=author_org,
                                    placeholder="KU Leuven / Onderwijs Vlaanderen / Diyanet",
                                )
                            with mc2:
                                m_year = st.text_input(
                                    t("meta_year_label", lang),
                                    value=pub_year,
                                    placeholder="2024",
                                )
                                m_type = st.selectbox(
                                    t("meta_type_label", lang),
                                    options=list(SOURCE_TYPE_KEYS),
                                    index=list(SOURCE_TYPE_KEYS).index(src_type_key),
                                    format_func=lambda k: t(f"src_type_{k}", lang),
                                )
                            m_url = st.text_input(
                                t("meta_url_label", lang),
                                value=source_url,
                                placeholder="https://...",
                            )
                            save_meta_btn = st.form_submit_button(t("save_btn", lang), type="primary")
                        if save_meta_btn:
                            db.update_document_metadata(d["id"], m_title, m_author, m_year, m_type, m_url)
                            st.success(t("meta_saved", lang))
                            st.rerun()

    # --- TAB 2: BÖLÜM YÖNETİMİ ---
    with tab2:
        st.subheader(t("add_section_heading", lang))
        with st.form("add_section_form", clear_on_submit=True):
            icon = st.text_input("Icon (Emoji)", value="📘")
            c1, c2, c3 = st.columns(3)
            with c1:
                n_tr = st.text_input("Bölüm Adı (Türkçe)*")
                d_tr = st.text_area("Kısa Açıklama (Türkçe)", height=70)
            with c2:
                n_nl = st.text_input("Thema Naam (Nederlands)*")
                d_nl = st.text_area("Korte beschrijving (Nederlands)", height=70)
            with c3:
                n_fr = st.text_input("Nom du thème (Français)*")
                d_fr = st.text_area("Courte description (Français)", height=70)
            add_sec_btn = st.form_submit_button(t("save_btn", lang), type="primary")

        if add_sec_btn:
            if n_tr.strip() and n_nl.strip() and n_fr.strip():
                db.create_section(icon, n_tr, n_nl, n_fr, d_tr, d_nl, d_fr)
                fsync.ensure_section_folders()
                st.success(t("saved_success", lang))
                st.rerun()
            else:
                st.warning(t("sec_fill_names_warn", lang))

        st.divider()
        st.subheader(t("edit_section_heading", lang))
        for s in sections:
            with st.expander(f"{s['icon']} {s['name_tr']} / {s['name_nl']} / {s['name_fr']}"):
                with st.form(f"edit_sec_{s['id']}"):
                    e_icon = st.text_input("Icon", value=s["icon"])
                    ec1, ec2, ec3 = st.columns(3)
                    with ec1:
                        en_tr = st.text_input("Türkçe Ad", value=s["name_tr"])
                        ed_tr = st.text_area("Türkçe Açıklama", value=s["desc_tr"], height=70)
                    with ec2:
                        en_nl = st.text_input("Nederlands Naam", value=s["name_nl"])
                        ed_nl = st.text_area("Nederlands Beschrijving", value=s["desc_nl"], height=70)
                    with ec3:
                        en_fr = st.text_input("Français Nom", value=s["name_fr"])
                        ed_fr = st.text_area("Français Description", value=s["desc_fr"], height=70)
                    upd_btn = st.form_submit_button(t("update_btn", lang), type="primary")

                if upd_btn:
                    db.update_section(s["id"], e_icon, en_tr, en_nl, en_fr, ed_tr, ed_nl, ed_fr)
                    st.success(t("saved_success", lang))
                    st.rerun()

                if st.button(f"🗑️ {t('delete_btn', lang)} ({s['name_tr']})", key=f"del_sec_{s['id']}"):
                    db.delete_section(s["id"])
                    st.success(t("deleted_success", lang))
                    st.rerun()

    # --- TAB 3: SIK SORULAN KARTLAR (FAQ) + TUTARLI QA ÖNBELLEĞİ ---
    with tab3:
        st.subheader(t("add_faq_heading", lang))
        if not sections:
            st.warning(t("faq_add_sec_first", lang))
        else:
            with st.form("add_faq_form", clear_on_submit=True):
                faq_sec_id = st.selectbox(
                    t("select_section", lang),
                    options=list(section_options.keys()),
                    format_func=lambda sid: section_options[sid],
                    key="new_faq_sec",
                )
                fc1, fc2, fc3 = st.columns(3)
                with fc1:
                    ft_tr = st.text_input("Kart Başlığı (Türkçe)*")
                    fq_tr = st.text_input("Kaynakta Aranacak Soru (TR - isteğe bağlı)")
                    fa_tr = st.text_area("Sabit/Onaylı Cevap (TR - boş bırakılırsa AI üretir)", height=100)
                with fc2:
                    ft_nl = st.text_input("Kaarttitel (Nederlands)*")
                    fq_nl = st.text_input("Zoekvraag (NL - optioneel)")
                    fa_nl = st.text_area("Vast antwoord (NL - leeg = AI genereert)", height=100)
                with fc3:
                    ft_fr = st.text_input("Titre de la carte (Français)*")
                    fq_fr = st.text_input("Question de recherche (FR - optionnel)")
                    fa_fr = st.text_area("Réponse fixe (FR - vide = généré par IA)", height=100)

                add_faq_btn = st.form_submit_button(t("save_btn", lang), type="primary")

            if add_faq_btn:
                if ft_tr.strip() and ft_nl.strip() and ft_fr.strip():
                    db.create_faq_card(
                        faq_sec_id, ft_tr, ft_nl, ft_fr, fq_tr, fq_nl, fq_fr, fa_tr, fa_nl, fa_fr
                    )
                    st.success(t("saved_success", lang))
                    st.rerun()
                else:
                    st.warning(t("faq_fill_titles_warn", lang))

        st.divider()
        st.subheader(t("edit_faq_heading", lang))
        all_cards = db.get_faq_cards()
        for card in all_cards:
            sec_lbl = get_localized(card, "section_name", lang)
            status_icons = []
            for code in ("tr", "nl", "fr"):
                if card.get(f"fixed_answer_{code}"):
                    status_icons.append(f"{code.upper()}:🟢")
                elif card.get(f"cached_answer_{code}"):
                    status_icons.append(f"{code.upper()}:🟡")
                else:
                    status_icons.append(f"{code.upper()}:⚪")
            status_str = " ".join(status_icons)

            card_head_title = get_localized(card, "title", lang)
            with st.expander(f"[{sec_lbl}] {card_head_title}  |  {status_str}"):
                st.caption(t("faq_legend", lang))

                for code, lang_name in LANGUAGES.items():
                    cached_val = (card.get(f"cached_answer_{code}") or "").strip()
                    if cached_val:
                        c_srcs = _safe_json_list(card.get(f"cached_sources_{code}"))
                        c_arefs = _safe_json_list(card.get(f"cached_academic_refs_{code}"))
                        st.info(
                            f"**{t('faq_ai_cache_title', lang, lang_name=lang_name)}** "
                            f"({t('faq_sources_count', lang, src_count=len(c_srcs), ref_count=len(c_arefs))})\n\n"
                            f"{cached_val}"
                        )
                        if st.button(
                            f"✅ {t('approve_cache_btn', lang)} ({lang_name})",
                            key=f"approve_{card['id']}_{code}",
                        ):
                            db.approve_faq_cache(card["id"], code)
                            st.success(t("approved_success", lang))
                            st.rerun()

                with st.form(f"edit_card_{card['id']}"):
                    e_sec_id = st.selectbox(
                        t("select_section", lang),
                        options=list(section_options.keys()),
                        index=list(section_options.keys()).index(card["section_id"]),
                        format_func=lambda sid: section_options[sid],
                    )
                    ec1, ec2, ec3 = st.columns(3)
                    with ec1:
                        et_tr = st.text_input("Başlık (TR)", value=card["title_tr"])
                        eq_tr = st.text_input("Soru (TR)", value=card["question_tr"])
                        ea_tr = st.text_area("Sabit Cevap (TR)", value=card["fixed_answer_tr"], height=120)
                    with ec2:
                        et_nl = st.text_input("Titel (NL)", value=card["title_nl"])
                        eq_nl = st.text_input("Vraag (NL)", value=card["question_nl"])
                        ea_nl = st.text_area("Vast antwoord (NL)", value=card["fixed_answer_nl"], height=120)
                    with ec3:
                        et_fr = st.text_input("Titre (FR)", value=card["title_fr"])
                        eq_fr = st.text_input("Question (FR)", value=card["question_fr"])
                        ea_fr = st.text_area("Réponse fixe (FR)", value=card["fixed_answer_fr"], height=120)

                    upd_card_btn = st.form_submit_button(t("update_btn", lang), type="primary")

                if upd_card_btn:
                    db.update_faq_card(
                        card["id"], e_sec_id, et_tr, et_nl, et_fr, eq_tr, eq_nl, eq_fr, ea_tr, ea_nl, ea_fr
                    )
                    st.success(t("saved_success", lang))
                    st.rerun()

                b1, b2 = st.columns(2)
                with b1:
                    if st.button(t("clear_card_cache_btn", lang), key=f"clr_cache_{card['id']}", use_container_width=True):
                        db.clear_faq_cache(card["id"])
                        st.success(t("cache_cleared", lang))
                        st.rerun()
                with b2:
                    if st.button(f"🗑️ {t('delete_btn', lang)}", key=f"del_card_{card['id']}", use_container_width=True):
                        db.delete_faq_card(card["id"])
                        st.success(t("deleted_success", lang))
                        st.rerun()

        st.divider()
        qc_h, qc_b = st.columns([7, 3])
        with qc_h:
            st.subheader(t("qa_cache_heading", lang))
            st.caption(t("qa_cache_desc", lang))
        with qc_b:
            if st.button(t("qa_cache_clear_all", lang), use_container_width=True):
                db.clear_qa_cache()
                st.success(t("cache_cleared", lang))
                st.rerun()

        qa_entries = db.get_qa_cache_entries(limit=50, only_current_version=True)
        if not qa_entries:
            st.info(t("qa_cache_empty", lang))
        else:
            for entry in qa_entries:
                e_lang = entry.get("lang", "nl").upper()
                e_hits = t("qa_cache_hits", lang, count=entry.get("hit_count", 1))
                e_srcs = _safe_json_list(entry.get("sources_json"))
                e_arefs = _safe_json_list(entry.get("academic_refs_json"))
                with st.expander(f"[{e_lang}] {entry['original_question']}  •  {e_hits}"):
                    st.caption(
                        f"🏛️ {len(e_srcs)} · 🎓 {len(e_arefs)} · 🕒 {entry.get('updated_at', '')}"
                    )
                    st.markdown(entry["answer"])
                    if sections:
                        pc1, pc2, pc3 = st.columns([5, 3, 2])
                        default_sec_idx = 0
                        sec_keys = list(section_options.keys())
                        if entry.get("section_id") in sec_keys:
                            default_sec_idx = sec_keys.index(entry["section_id"])
                        with pc1:
                            promo_sec_id = st.selectbox(
                                t("select_section", lang),
                                options=sec_keys,
                                index=default_sec_idx,
                                format_func=lambda sid: section_options[sid],
                                key=f"promo_sec_{entry['id']}",
                                label_visibility="collapsed",
                            )
                        with pc2:
                            if st.button(
                                t("qa_cache_promote_btn", lang),
                                key=f"promo_btn_{entry['id']}",
                                use_container_width=True,
                            ):
                                db.promote_qa_cache_to_faq(entry["id"], promo_sec_id)
                                st.success(t("qa_cache_promoted_ok", lang))
                                st.rerun()
                        with pc3:
                            if st.button(
                                f"🗑️ {t('delete_btn', lang)}",
                                key=f"del_qa_cache_{entry['id']}",
                                use_container_width=True,
                            ):
                                db.delete_qa_cache_entry(entry["id"])
                                st.success(t("deleted_success", lang))
                                st.rerun()

    # --- TAB 4: İÇERİK UZMANI ---
    with tab4:
        render_expert_tab(sections, section_options)

    # --- TAB 5: AYARLAR ---
    with tab5:
        st.subheader(t("answer_mode_heading", lang))
        current_mode = rag.get_answer_mode()
        mode_labels = {
            rag.ANSWER_MODE_ENRICHED: t("mode_enriched_label", lang),
            rag.ANSWER_MODE_STRICT: t("mode_strict_label", lang),
        }
        with st.form("answer_mode_form"):
            chosen_mode = st.radio(
                "Cevap Modu",
                options=list(rag.VALID_ANSWER_MODES),
                index=list(rag.VALID_ANSWER_MODES).index(current_mode) if current_mode in rag.VALID_ANSWER_MODES else 0,
                format_func=lambda m: mode_labels[m],
                label_visibility="collapsed",
            )
            save_mode_btn = st.form_submit_button(t("save_btn", lang), type="primary")

        if save_mode_btn:
            db.set_setting("answer_mode", chosen_mode)
            os.environ["ANSWER_MODE"] = chosen_mode
            if not IS_CLOUD_ENV and os.path.exists(ENV_PATH):
                save_env_settings(
                    os.getenv("GEMINI_API_KEY", ""),
                    os.getenv("ADMIN_PASSWORD", "admin123"),
                    rag.get_generation_model(),
                    chosen_mode,
                )
            st.success(t("mode_saved_notice", lang))
            if IS_CLOUD_ENV:
                st.caption(f'Streamlit Secrets: `ANSWER_MODE = "{chosen_mode}"`')

        st.divider()
        st.subheader(t("settings_api_heading", lang))
        with st.form("settings_update_form"):
            new_api_key = st.text_input(
                t("settings_api_key_label", lang),
                value=os.getenv("GEMINI_API_KEY", ""),
                type="password",
            )
            new_admin_pwd = st.text_input(
                t("settings_admin_pwd_label", lang),
                value=os.getenv("ADMIN_PASSWORD", ""),
                type="password",
            )
            new_model_name = st.text_input(
                t("settings_model_label", lang),
                value=rag.get_generation_model(),
                help=t("settings_model_help", lang),
            )
            save_set_btn = st.form_submit_button(t("save_btn", lang), type="primary")
        if save_set_btn:
            if IS_CLOUD_ENV:
                st.warning(t("settings_cloud_warn", lang))
            elif new_api_key.strip() and new_admin_pwd.strip():
                save_env_settings(new_api_key, new_admin_pwd, new_model_name, rag.get_answer_mode())
                st.success(t("saved_success", lang))
            else:
                st.error(t("settings_empty_err", lang))

        st.divider()
        st.subheader(t("export_db_heading", lang))
        st.caption(t("export_db_desc", lang))
        if st.button(t("export_db_btn", lang), use_container_width=False):
            try:
                st.session_state["export_db_bytes"] = db.export_clean_db_bytes()
                st.success(t("export_db_ready", lang))
            except Exception as exc:
                st.error(f"{t('export_db_err', lang)}: {exc}")

        if st.session_state.get("export_db_bytes"):
            st.download_button(
                t("export_db_download", lang),
                data=st.session_state["export_db_bytes"],
                file_name="app.db",
                mime="application/octet-stream",
            )


# ---------------- SAYFA YÖNLENDİRME ----------------

if st.session_state.page == "admin" and not HIDE_ADMIN_PANEL:
    render_admin_page()
elif st.session_state.page == "section":
    render_section_page()
else:
    render_home_page()
