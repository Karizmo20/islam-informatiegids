import math
import re
import time
from typing import Any

from google.genai import types
from pydantic import BaseModel

import database as db
import rag_engine as rag

EXPERT_SYSTEM_INSTRUCTION = """
Sen Avrupa ortaokul ve lise eğitimi (özellikle Belçika ve Flaman bölgesi - secundair onderwijs) ile akademik İslam ilahiyatı alanında uzman, çok dilli bir içerik danışmanı ve editörüsün.

GÖREVİN:
Belçika'nın Flaman bölgesindeki okullarda çalışan, Müslüman olmayan öğretmenler için hazırlanmış çok dilli (Türkçe, Felemenkçe, Fransızca) İslam bilgi rehberine içerik üretmek, mevcut içerikleri denetlemek ve güncellemek.

TEMEL İLKELERİN:
1. İSLAM İLAHİYATI STANDARTLARI:
   - Fetva dili veya kişisel hüküm kullanma; klasik ve güncel akademik İslam ilahiyatındaki yerleşik görüşü nesnel, saygılı ve sade dille aktar.
   - Mezhep çeşitliliğini gözet: Belçika ve Avrupa'daki öğrenci profili çeşitlidir (örneğin Türk kökenli ailelerde Hanefi, Fas/Kuzey Afrika kökenli ailelerde Maliki geleneği yaygındır). Pratik okul hayatını etkileyen mezhep farklılıklarını (Hanefi, Maliki, Şafii, Hanbeli; gerekirse Sünni/Şii) birini diğerine üstün tutmadan kısaca belirt.
   - Din ile kültürü ayır: Dini bir hüküm (farz, vacip, sünnet) ile ailevi/kültürel alışkanlıkları açıkça birbirinden ayır.
   - AYET VE HADİS KURALI (ÇOK ÖNEMLİ): Kaynakta geçen Kur'an ayeti veya hadis metinlerini ASLA başka bir dile çevirme. Kaynakta geçtiği dilde ve biçimde tırnak içinde aynen koru; öğretmenin anlaması için yanına veya altına hedef dilde kısa, sade bir açıklama ekle.

2. AVRUPA ORTAOKUL VE LİSE PEDAGOJİSİ (12-18 YAŞ):
   - Okuyucu, dini bilgisi sınırlı bir ortaokul/lise öğretmenidir. Teknik dini kavramları (abdest, farz, kaza, büluğ, helal vb.) ilk geçtiğinde parantez içinde sade dille açıkla.
   - 12-18 yaş aralığı ergenlik, kimlik gelişimi ve dini sorumluluğun (büluğ) başladığı dönemdir. Öğrenciyi damgalamayan, kapsayıcı, diyalog odaklı ve pratik pedagojik ipuçları sun.
   - Okul yönetmelikleri (schoolreglement; GO!, Katholiek Onderwijs Vlaanderen, OVSG vb.) okuldan okula değişebilir. Bağlayıcı hukuki hüküm verme; uygun yerlerde okul yönetmeliği ve veli/öğrenci iletişimine atıf yap.
   - Bir lise öğretmeni cevabı 30 saniyede okuyup sınıfta doğru adımı atabilmelidir: kısa, net, maddeli veya 2-3 kısa paragraf halinde yaz.

3. ÇOK DİLLİ TUTARLILIK (TR / NL / FR):
   - Mekanik kelime çevirisi yapma; her dilde doğal ve pedagojik dil kullan.
   - Felemenkçe için Hollanda yerine Flaman eğitim terminolojisini tercih et (secundair onderwijs, leerlingen, lichamelijke opvoeding / LO, schoolreglement, middagpauze, meerdaagse uitstap).
""".strip()


class GeneratedFaqCard(BaseModel):
    title_tr: str
    title_nl: str
    title_fr: str
    question_tr: str
    question_nl: str
    question_fr: str
    fixed_answer_tr: str
    fixed_answer_nl: str
    fixed_answer_fr: str
    expert_note: str


class GeneratedSectionWithCards(BaseModel):
    icon: str
    name_tr: str
    name_nl: str
    name_fr: str
    desc_tr: str
    desc_nl: str
    desc_fr: str
    cards: list[GeneratedFaqCard]
    expert_note: str


class AuditedFaqCard(BaseModel):
    audit_summary: str
    title_tr: str
    title_nl: str
    title_fr: str
    question_tr: str
    question_nl: str
    question_fr: str
    fixed_answer_tr: str
    fixed_answer_nl: str
    fixed_answer_fr: str


class GeneratedSourceDocument(BaseModel):
    suggested_filename: str
    document_text: str
    expert_note: str


def _call_gemini_structured(user_prompt: str, schema_cls: type[BaseModel], temperature: float = 0.2) -> BaseModel:
    client = rag._get_client()
    response = rag._generate_content_with_retry(
        client=client,
        model=rag.get_generation_model(),
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=EXPERT_SYSTEM_INSTRUCTION,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema_cls,
        ),
        max_retries=5,
    )
    return schema_cls.model_validate_json(response.text)


def _fetch_reference_context(topic: str, section_id: int | None = None, top_k: int = 5) -> str:
    if db.count_total_chunks() == 0:
        return ""
    try:
        q_emb = rag.embed_texts([topic], task_type="RETRIEVAL_QUERY")[0]
        chunks = db.search_similar_chunks(q_emb, section_id=section_id, top_k=top_k)
        if not chunks and section_id is not None:
            chunks = db.search_similar_chunks(q_emb, section_id=None, top_k=top_k)
        useful = [c for c in chunks if c["score"] >= 0.30]
        if not useful:
            return ""
        parts = []
        for c in useful:
            parts.append(f"[Kaynak: {c['filename']} | {c['page_label']}]\n{c['content']}")
        return "\n\n---\n\n".join(parts)
    except Exception:
        return ""


def generate_faq_card_draft(
    topic: str,
    section_name: str,
    section_id: int | None = None,
    use_uploaded_sources: bool = True,
    ui_lang: str = "tr",
    extra_instructions: str = "",
) -> dict[str, Any]:
    ref_context = _fetch_reference_context(topic, section_id=section_id) if use_uploaded_sources else ""
    ref_block = (
        f"\nUYGULAMADA YÜKLÜ İLGİLİ KAYNAK PARÇALARI (öncelikle bunlarla uyumlu ol, ayet/hadis varsa çevirmeden koru):\n{ref_context}"
        if ref_context
        else "\n(Yüklü kaynaklarda doğrudan eşleşme bulunmadı; akademik İslam ilahiyatı ve Avrupa ortaokul/lise pedagojisi bilgine dayanarak taslak hazırla.)"
    )
    extra_block = f"\nEK YÖNETİCİ TALİMATI: {extra_instructions.strip()}" if extra_instructions.strip() else ""

    prompt = f"""
Hedef Bölüm: {section_name}
İstenen Konu: {topic}
{extra_block}
{ref_block}

GÖREV:
Bu konu için öğretmenlere yönelik 1 adet çok dilli (TR, NL, FR) Sık Sorulan Konu (FAQ) kartı taslağı oluştur.
- `title_tr`, `title_nl`, `title_fr`: Kart üzerinde görünecek kısa, net soru başlığı.
- `question_tr`, `question_nl`, `question_fr`: Kaynaklarda arama yapılırken kullanılacak açık soru cümlesi.
- `fixed_answer_tr`, `fixed_answer_nl`, `fixed_answer_fr`: Öğretmenin 30 saniyede okuyup sınıfta uygulayabileceği kısa, net, tarafsız ve pedagojik onaylı cevap (varsa mezhep farklılığı ve okul içi pratik ipucu dahil).
- `expert_note`: Yöneticiye yönelik kısa editör notu (dili: `{ui_lang}` — hangi teolojik/pedagojik noktalara dikkat edildiğini 2-3 cümlede özetle).
""".strip()

    parsed = _call_gemini_structured(prompt, GeneratedFaqCard)
    data = parsed.model_dump()
    data["used_sources_context"] = bool(ref_context)
    return data


def generate_section_draft(
    theme_idea: str,
    card_count: int = 3,
    ui_lang: str = "tr",
    extra_instructions: str = "",
) -> dict[str, Any]:
    existing_sections = db.get_all_sections()
    existing_names = ", ".join(f"{s['name_tr']} ({s['name_nl']})" for s in existing_sections) or "Yok"
    extra_block = f"\nEK YÖNETİCİ TALİMATI: {extra_instructions.strip()}" if extra_instructions.strip() else ""

    prompt = f"""
Mevcut Bölümler (çakışma olmasın): {existing_names}
Yeni Bölüm Fikri: {theme_idea}
Önerilecek Başlangıç Kartı Sayısı: {card_count}
{extra_block}

GÖREV:
Avrupa (özellikle Belçika/Flaman bölgesi) ortaokul ve lise öğretmenleri için yeni bir bölüm ve bu bölümün altına eklenecek {card_count} adet öncelikli Sık Sorulan Konu (FAQ) kartı tasarla.
- `icon`: Konuya uygun tek bir emoji.
- `name_tr`, `name_nl`, `name_fr`: Üç dilde kısa ve net bölüm adı.
- `desc_tr`, `desc_nl`, `desc_fr`: Tek cümlelik net açıklama.
- `cards`: Tam olarak {card_count} adet, her biri TR/NL/FR başlık, soru ve kısa onaylı cevap içeren pratik okul kartı.
- `expert_note`: Yöneticiye yönelik kısa tasarım gerekçesi (dili: `{ui_lang}`).
""".strip()

    parsed = _call_gemini_structured(prompt, GeneratedSectionWithCards)
    return parsed.model_dump()


def audit_and_improve_card(
    card: dict[str, Any],
    section_name: str,
    user_instruction: str = "",
    use_uploaded_sources: bool = True,
    ui_lang: str = "tr",
) -> dict[str, Any]:
    topic_query = card.get("question_tr") or card.get("title_tr") or card.get("title_nl") or ""
    ref_context = (
        _fetch_reference_context(topic_query, section_id=card.get("section_id"))
        if use_uploaded_sources and topic_query
        else ""
    )
    ref_block = (
        f"\nUYGULAMADA YÜKLÜ İLGİLİ KAYNAKLAR:\n{ref_context}"
        if ref_context
        else "\n(İlgili yüklü kaynak parçası bulunamadı; genel ilahiyat ve pedagoji standartlarına göre denetle.)"
    )
    instr_block = (
        f"YÖNETİCİNİN ÖZEL GÜNCELLEME TALEBİ: {user_instruction.strip()}"
        if user_instruction.strip()
        else "YÖNETİCİNİN ÖZEL TALEBİ: Genel teolojik doğruluk, mezhep kapsayıcılığı, 12-18 yaş Avrupa lise pedagojisi ve TR/NL/FR tutarlılığı açısından denetleyip iyileştir. Eğer bir dilde sabit cevap boşsa ama AI önbellek cevabı varsa, önbellek cevabını denetleyip iyileştirerek sabit cevap olarak hazırla."
    )

    prompt = f"""
Bölüm: {section_name}
{instr_block}

MEVCUT KART VERİLERİ:
- Başlık TR: {card.get('title_tr', '')}
- Başlık NL: {card.get('title_nl', '')}
- Başlık FR: {card.get('title_fr', '')}
- Soru TR: {card.get('question_tr', '')}
- Soru NL: {card.get('question_nl', '')}
- Soru FR: {card.get('question_fr', '')}
- Mevcut Sabit Cevap TR: {card.get('fixed_answer_tr', '') or '(BOŞ)'}
- Mevcut Sabit Cevap NL: {card.get('fixed_answer_nl', '') or '(BOŞ)'}
- Mevcut Sabit Cevap FR: {card.get('fixed_answer_fr', '') or '(BOŞ)'}
- Mevcut AI Önbellek Cevabı TR: {card.get('cached_answer_tr', '') or '(BOŞ)'}
- Mevcut AI Önbellek Cevabı NL: {card.get('cached_answer_nl', '') or '(BOŞ)'}
- Mevcut AI Önbellek Cevabı FR: {card.get('cached_answer_fr', '') or '(BOŞ)'}
{ref_block}

GÖREV:
1. Mevcut kartı 5 kritere göre denetle: (a) teolojik doğruluk ve fetva dilinden kaçınma, (b) mezhep çeşitliliği ve din-kültür ayrımı, (c) ayet/hadis çevirmeme kuralı, (d) Avrupa ortaokul/lise pedagojisi ve tarafsız okul dili, (e) TR/NL/FR terminoloji tutarlılığı.
2. `audit_summary` alanında tespit ettiğin eksikleri ve yaptığın iyileştirmeleri madde madde özetle (dili: `{ui_lang}`).
3. Tüm alanların (`title_*`, `question_*`, `fixed_answer_*`) güncellenmiş, onaylanmaya hazır son hallerini üret.
""".strip()

    parsed = _call_gemini_structured(prompt, AuditedFaqCard)
    return parsed.model_dump()


def generate_source_document_draft(
    topic: str,
    section_name: str,
    doc_lang: str = "tr",
    ui_lang: str = "tr",
    extra_instructions: str = "",
) -> dict[str, Any]:
    lang_names = {
        "tr": "Türkçe",
        "nl": "Nederlands (Vlaams secundair onderwijs)",
        "fr": "Français",
        "en": "English",
    }
    target_lang_name = lang_names.get(doc_lang, doc_lang)
    extra_block = f"\nEK YÖNETİCİ TALİMATI: {extra_instructions.strip()}" if extra_instructions.strip() else ""

    prompt = f"""
Hedef Bölüm: {section_name}
Konu: {topic}
Dokümanın Yazılacağı Dil: {target_lang_name}
{extra_block}

GÖREV:
Bu uygulamanın vektör araması (RAG) için yüksek kaliteli, yapılandırılmış bir kaynak rehber dokümanı yaz.
KURALLAR:
- Dokümanın tamamını `{target_lang_name}` dilinde yaz.
- Metin uygulamada parçalara bölüneceği için her alt başlık (`## Başlık`) kendi başına okunduğunda tam anlaşılır olsun; "yukarıda bahsedildiği gibi" gibi belirsiz atıflar yapma.
- Pratik ortaokul ve lise (12-18 yaş) okul durumlarını, dini arka planı, mezhep farklılıklarını (Hanefi, Maliki, Şafii vb.) ve din-kültür ayrımını açıkça işle.
- Kur'an ayeti veya hadis aktaracaksan orijinal/kaynak biçimini tırnak içinde koru ve altına hedef dilde sade açıklama ekle.
- `suggested_filename`: Türkçe karakter ve boşluk içermeyen, `.txt` ile biten temiz bir dosya adı öner (ör. `ramazan_sinav_rehberi_nl.txt`).
- `document_text`: Yüklenmeye hazır tam doküman metni (yaklaşık 700-1200 kelime, net alt başlıklarla).
- `expert_note`: Yöneticiye yönelik kısa özet notu (dili: `{ui_lang}`).
""".strip()

    parsed = _call_gemini_structured(prompt, GeneratedSourceDocument, temperature=0.25)
    data = parsed.model_dump()
    fname = data["suggested_filename"].strip()
    fname = re.sub(r"[^a-zA-Z0-9._-]", "_", fname)
    if not fname.lower().endswith(".txt"):
        fname += ".txt"
    data["suggested_filename"] = fname
    return data
