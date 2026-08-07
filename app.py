"""ממשק Streamlit למערכת התקנון."""
import json
import re
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

import db
import vectors
from config import EMBEDDING_MODEL, GEMINI_API_KEY
from load_takanon import MODEL as GENERATION_MODEL
from load_takanon import build_chunks, build_full_text, extract_sections

EVAL_PATH = Path(__file__).parent / "data" / "eval_queries.json"
RETRIEVAL_GOLD_PATH = Path(__file__).parent / "eval" / "gold_queries.json"


def _section_sort_key(section_number: str) -> tuple:
    try:
        return tuple(int(p) for p in section_number.split("."))
    except ValueError:
        return (float("inf"),)


# ---------- טאב 1: סקירת נתחים ----------


def _normalize_uploaded_chunk(raw: dict) -> dict:
    page = raw.get("source_page", raw.get("page"))
    chunk_index = raw.get("chunk_index", 0)
    return {
        "section_number": str(raw.get("section_number", "")).strip(),
        "chapter": str(raw.get("chapter_title", raw.get("chapter", ""))).strip(),
        "content": str(raw.get("text", raw.get("content", ""))).strip(),
        "summary": str(raw.get("summary", "")).strip(),
        "page": int(page) if str(page).strip() not in ("", "None") else None,
        "chunk_index": int(chunk_index) if str(chunk_index).strip() not in ("", "None") else 0,
    }


def _validate_upload_chunk(chunk: dict, seen: set) -> str | None:
    if not chunk["section_number"]:
        return "מספר סעיף חסר"
    if not chunk["content"]:
        return "טקסט ריק"
    key = (chunk["section_number"], chunk["chunk_index"])
    if key in seen:
        return "כפילות (סעיף + אינדקס נתח) בתוך הקובץ שהועלה"
    seen.add(key)
    return None


def render_chunk_upload():
    st.subheader("טעינת נתחים חדשים")
    uploaded = st.file_uploader("קובץ PDF או JSON של נתחים", type=["pdf", "json"], key="chunk_upload")
    if uploaded is None:
        return

    candidates = []
    parse_error = None
    if uploaded.name.lower().endswith(".pdf"):
        try:
            reader = PdfReader(uploaded)
            pages = [page.extract_text() or "" for page in reader.pages]
            full_text, page_offsets = build_full_text(pages)
            sections = extract_sections(full_text, page_offsets)
            candidates = [{**c, "summary": ""} for c in build_chunks(sections)]
        except Exception as e:
            parse_error = f"שגיאה בקריאת ה-PDF: {e}"
    else:
        try:
            raw_items = json.loads(uploaded.getvalue().decode("utf-8"))
            if not isinstance(raw_items, list):
                raise ValueError("הקובץ חייב להכיל רשימה של נתחים")
            candidates = [_normalize_uploaded_chunk(item) for item in raw_items]
        except Exception as e:
            parse_error = f"שגיאה בקריאת ה-JSON: {e}"

    if parse_error:
        st.error(parse_error)
        return

    seen: set = set()
    validated = [(c, _validate_upload_chunk(c, seen)) for c in candidates]
    valid_count = sum(1 for _, reason in validated if reason is None)

    report_df = pd.DataFrame(
        [
            {
                "מספר סעיף": c["section_number"],
                "אינדקס נתח": c["chunk_index"],
                "עמוד": c["page"],
                "תקין": "✅" if reason is None else f"❌ {reason}",
            }
            for c, reason in validated
        ]
    )
    st.write(f"דוח בדיקה: {valid_count} תקינים מתוך {len(candidates)}")
    st.dataframe(report_df, width="stretch", hide_index=True)

    if valid_count == 0:
        st.warning("אין נתחים תקינים לטעינה.")
        return

    if st.button("אשר וטען ל-Neon", key="confirm_chunk_upload"):
        inserted = updated = 0
        for c, reason in validated:
            if reason is not None:
                continue
            was_inserted = db.upsert_chunk(
                section_number=c["section_number"],
                chapter=c["chapter"],
                content=c["content"],
                summary=c["summary"],
                page=c["page"],
                chunk_index=c["chunk_index"],
            )
            if was_inserted:
                inserted += 1
            else:
                updated += 1
        st.success(f"נטענו {inserted} נתחים חדשים, {updated} עודכנו.")
        st.rerun()


def render_chunk_review():
    st.subheader("סקירת נתחים (Chunks)")

    chunks = db.list_chunks()
    if not chunks:
        st.info("אין עדיין נתחים בטבלה. הריצו את load_takanon.py כדי לטעון את התקנון.")
        render_chunk_upload()
        return

    df = pd.DataFrame(chunks).set_index("id")
    df = df.rename(
        columns={
            "section_number": "מספר סעיף",
            "chapter": "כותרת פרק",
            "summary": "תקציר",
            "content": "טקסט",
            "page": "עמוד מקור",
            "chunk_index": "אינדקס נתח",
        }
    )

    col1, col2 = st.columns(2)
    with col1:
        section_options = ["הכל"] + sorted(df["מספר סעיף"].unique(), key=_section_sort_key)
        section_filter = st.selectbox("סנן לפי סעיף", section_options, key="chunk_section_filter")
    with col2:
        search_text = st.text_input("חיפוש חופשי (טקסט / תקציר / כותרת פרק)", key="chunk_search")

    filtered = df.copy()
    if section_filter != "הכל":
        filtered = filtered[filtered["מספר סעיף"] == section_filter]
    if search_text.strip():
        needle = search_text.strip()
        mask = (
            filtered["טקסט"].str.contains(needle, case=False, na=False)
            | filtered["תקציר"].str.contains(needle, case=False, na=False)
            | filtered["כותרת פרק"].str.contains(needle, case=False, na=False)
        )
        filtered = filtered[mask]

    st.caption(f"מציג {len(filtered)} מתוך {len(df)} נתחים")

    edited = st.data_editor(
        filtered,
        num_rows="fixed",
        width="stretch",
        key="chunk_editor",
    )

    if st.button("שמור שינויים", key="save_chunks"):
        errors = []
        for row_id, row in edited.iterrows():
            try:
                db.update_chunk_by_id(
                    row_id=int(row_id),
                    section_number=str(row["מספר סעיף"]).strip(),
                    chapter=str(row["כותרת פרק"]).strip(),
                    summary=str(row["תקציר"]).strip(),
                    content=str(row["טקסט"]).strip(),
                    page=int(row["עמוד מקור"]) if pd.notna(row["עמוד מקור"]) else None,
                    chunk_index=int(row["אינדקס נתח"]),
                )
            except Exception as e:
                errors.append(f"סעיף {row['מספר סעיף']} (id={row_id}): {e}")
        st.success(f"נשמרו {len(edited) - len(errors)} מתוך {len(edited)} נתחים.")
        if errors:
            st.error("שגיאות:\n" + "\n".join(errors))

    st.divider()
    render_chunk_upload()


# ---------- טאב 2: בניית סט זהב ----------


def _load_gold_items() -> list[dict]:
    if EVAL_PATH.exists():
        with open(EVAL_PATH, encoding="utf-8") as f:
            raw_items = json.load(f)
    else:
        raw_items = []
    items = []
    for raw in raw_items:
        items.append(
            {
                "id": raw.get("id") or str(uuid.uuid4()),
                "query": raw.get("query", ""),
                "relevant_sections": raw.get("relevant_sections") or raw.get("expected_section_number") or [],
                "answer": raw.get("answer", ""),
                "verified": raw.get("verified", False),
                "reviewer_note": raw.get("reviewer_note", ""),
            }
        )
    return items


def _save_gold_items(items: list[dict], deleted_ids: set):
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    for item in items:
        db.upsert_eval_query(
            id=item["id"],
            query=item["query"],
            expected_sections=item["relevant_sections"],
            answer=item["answer"],
            verified=item["verified"],
            reviewer_note=item["reviewer_note"],
        )
    for deleted_id in deleted_ids:
        db.delete_eval_query(deleted_id)


def _add_gold_item():
    st.session_state["gold_items"].append(
        {
            "id": str(uuid.uuid4()),
            "query": "",
            "relevant_sections": [],
            "answer": "",
            "verified": False,
            "reviewer_note": "",
        }
    )
    st.session_state["gold_idx"] = len(st.session_state["gold_items"]) - 1


def render_gold_set():
    st.subheader("בניית סט זהב (Gold Dataset)")

    if "gold_items" not in st.session_state:
        st.session_state["gold_items"] = _load_gold_items()
        st.session_state["gold_deleted_ids"] = set()
        st.session_state["gold_idx"] = 0

    items = st.session_state["gold_items"]

    if not items:
        st.info("אין פריטים עדיין.")
        if st.button("➕ הוסף פריט ראשון"):
            _add_gold_item()
            st.rerun()
        return

    metrics_slot = st.container()  # מתמלא בסוף, אחרי שהטופס למטה מעדכן את item["verified"] בריצה הזו

    idx = max(0, min(st.session_state["gold_idx"], len(items) - 1))
    st.session_state["gold_idx"] = idx

    nav1, nav2, nav3 = st.columns([1, 2, 1])
    with nav1:
        if st.button("◀ הקודם", disabled=idx == 0):
            st.session_state["gold_idx"] -= 1
            st.rerun()
    with nav2:
        st.markdown(f"<div style='text-align:center'>פריט {idx + 1} מתוך {len(items)}</div>", unsafe_allow_html=True)
    with nav3:
        if st.button("הבא ▶", disabled=idx >= len(items) - 1):
            st.session_state["gold_idx"] += 1
            st.rerun()

    item = items[idx]

    item["query"] = st.text_area("שאלה", value=item["query"], key=f"query_{item['id']}")
    sections_str = st.text_input(
        "סעיפים רלוונטיים (מופרדים בפסיק)",
        value=", ".join(item["relevant_sections"]),
        key=f"sections_{item['id']}",
    )
    item["relevant_sections"] = [s.strip() for s in sections_str.split(",") if s.strip()]
    item["answer"] = st.text_area("תשובה", value=item["answer"], key=f"answer_{item['id']}")
    verified_choice = st.radio(
        "סטטוס בדיקה",
        ["דורש עבודה ✏️", "מאומת ✅"],
        index=1 if item["verified"] else 0,
        key=f"verified_{item['id']}",
        horizontal=True,
    )
    item["verified"] = verified_choice == "מאומת ✅"
    item["reviewer_note"] = st.text_area("הערת בודק/ת", value=item["reviewer_note"], key=f"note_{item['id']}")

    with metrics_slot:
        unverified = sum(1 for it in items if not it["verified"])
        col1, col2 = st.columns(2)
        col1.metric("סה״כ פריטים", len(items))
        col2.metric("לא מאומתים", unverified)

    action1, action2, action3 = st.columns(3)
    with action1:
        if st.button("➕ הוסף פריט חדש"):
            _add_gold_item()
            st.rerun()
    with action2:
        if st.button("🗑️ מחק פריט זה"):
            st.session_state["gold_deleted_ids"].add(item["id"])
            items.pop(idx)
            st.session_state["gold_idx"] = max(0, idx - 1)
            st.rerun()
    with action3:
        if st.button("💾 שמור הכל"):
            _save_gold_items(items, st.session_state["gold_deleted_ids"])
            st.session_state["gold_deleted_ids"] = set()
            st.success("נשמר ל-data/eval_queries.json ול-Neon.")


# ---------- טאב 3: הערכת אחזור ----------


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


@st.cache_resource(show_spinner="בונה אינדקס BM25...")
def _build_bm25_index():
    sections = db.list_chunks()
    corpus_tokens = [_tokenize(s["content"]) for s in sections]
    return BM25Okapi(corpus_tokens), sections


@st.cache_data(show_spinner=False)
def _embed_query(query: str, model: str) -> list[float]:
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.embed_content(
        model=model,
        contents=query,
        config=types.EmbedContentConfig(output_dimensionality=vectors.DIMENSION),
    )
    return response.embeddings[0].values


def _sparse_search(query: str, top_k: int) -> list[int]:
    bm25, sections = _build_bm25_index()
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [sections[i]["id"] for i in ranked]


def _dense_search(query: str, top_k: int) -> list[int]:
    query_vector = _embed_query(query, EMBEDDING_MODEL)
    matches = vectors.search(query_vector, top_k)
    ids = []
    for m in matches:
        try:
            ids.append(int(m.id.removeprefix("section-")))
        except ValueError:
            continue
    return ids


def _reciprocal_rank(ranked_ids: list[int], relevant_ids: set) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def _recall_at_k(ranked_ids: list[int], relevant_ids: set) -> float:
    if not relevant_ids:
        return 0.0
    return len(set(ranked_ids) & relevant_ids) / len(relevant_ids)


def _bootstrap_retrieval_gold() -> list[dict]:
    """אם עוד אין eval/gold_queries.json - בונה אחד ראשוני מתוך data/eval_queries.json,
    ע"י תרגום מספרי סעיפים (section_number, לא ייחודי בין נתחים) למזהי שורה ב-Neon (id, כן ייחודי)."""
    if not EVAL_PATH.exists():
        return []
    with open(EVAL_PATH, encoding="utf-8") as f:
        curated = json.load(f)
    sections = db.list_chunks()
    ids_by_section_number: dict[str, list[int]] = {}
    for s in sections:
        ids_by_section_number.setdefault(s["section_number"], []).append(s["id"])

    bootstrapped = []
    for item in curated:
        ids = []
        for sec_num in item.get("relevant_sections") or []:
            ids.extend(ids_by_section_number.get(sec_num, []))
        if item.get("query") and ids:
            bootstrapped.append({"query": item["query"], "relevant_section_ids": sorted(set(ids))})

    if bootstrapped:
        RETRIEVAL_GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RETRIEVAL_GOLD_PATH, "w", encoding="utf-8") as f:
            json.dump(bootstrapped, f, ensure_ascii=False, indent=2)
    return bootstrapped


def _load_retrieval_gold() -> list[dict]:
    if RETRIEVAL_GOLD_PATH.exists():
        with open(RETRIEVAL_GOLD_PATH, encoding="utf-8") as f:
            return json.load(f)
    return _bootstrap_retrieval_gold()


def render_retrieval_gold_editor() -> list[dict]:
    if "retrieval_gold" not in st.session_state:
        st.session_state["retrieval_gold"] = _load_retrieval_gold()

    uploaded = st.file_uploader(
        "העלאת קובץ gold_queries.json (מחליף את הרשימה הנוכחית)", type=["json"], key="retrieval_gold_upload"
    )
    if uploaded is not None:
        try:
            new_items = json.loads(uploaded.getvalue().decode("utf-8"))
            if not isinstance(new_items, list):
                raise ValueError("הקובץ חייב להכיל רשימה")
            st.session_state["retrieval_gold"] = new_items
            st.success(f"נטענו {len(new_items)} שאילתות מהקובץ (לא נשמר עדיין - לחצו שמור).")
        except Exception as e:
            st.error(f"שגיאה בטעינת הקובץ: {e}")

    rows = [
        {
            "שאלה": item.get("query", ""),
            "מזהי סעיפים רלוונטיים (מופרדים בפסיק)": ", ".join(
                str(i) for i in item.get("relevant_section_ids", [])
            ),
        }
        for item in st.session_state["retrieval_gold"]
    ]
    df = pd.DataFrame(rows, columns=["שאלה", "מזהי סעיפים רלוונטיים (מופרדים בפסיק)"])

    edited = st.data_editor(df, num_rows="dynamic", width="stretch", key="retrieval_gold_editor")

    if st.button("💾 שמור סט זהב לאחזור", key="save_retrieval_gold"):
        items = []
        for _, row in edited.iterrows():
            query = str(row["שאלה"]).strip()
            if not query:
                continue
            ids = [int(x) for x in re.findall(r"\d+", str(row["מזהי סעיפים רלוונטיים (מופרדים בפסיק)"]))]
            items.append({"query": query, "relevant_section_ids": ids})
        st.session_state["retrieval_gold"] = items
        RETRIEVAL_GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RETRIEVAL_GOLD_PATH, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
        st.success(f"נשמרו {len(items)} שאילתות ל-eval/gold_queries.json")

    return st.session_state["retrieval_gold"]


RETRIEVERS = [
    ("BM25 (rank_bm25)", _sparse_search),
    (None, _dense_search),  # השם נקבע בזמן ריצה לפי EMBEDDING_MODEL, כדי שיהיה ניתן לזהות איזה מודל רץ
]


def run_retrieval_evaluation(gold_items: list[dict], top_k: int) -> list[dict]:
    retrievers = [(name or f"Dense ({EMBEDDING_MODEL})", fn) for name, fn in RETRIEVERS]
    total_steps = len(gold_items) * len(retrievers)
    progress = st.progress(0.0, text="מריץ הערכת אחזור...")
    done = 0

    per_query_rows = []
    for item in gold_items:
        relevant_ids = set(item.get("relevant_section_ids") or [])
        for model_name, search_fn in retrievers:
            ranked_ids = search_fn(item["query"], top_k)
            per_query_rows.append(
                {
                    "query": item["query"],
                    "model": model_name,
                    "relevant_section_ids": sorted(relevant_ids),
                    "ranked_ids": ranked_ids,
                    "reciprocal_rank": _reciprocal_rank(ranked_ids, relevant_ids),
                    "recall_at_k": _recall_at_k(ranked_ids, relevant_ids),
                }
            )
            done += 1
            progress.progress(done / total_steps, text=f"מריץ הערכת אחזור... ({done}/{total_steps})")

    progress.empty()
    return per_query_rows


def render_retrieval_results(per_query_rows: list[dict], top_k: int, gold_items: list[dict]):
    results_df = pd.DataFrame(per_query_rows)

    st.markdown("#### השוואת מודלים")
    summary = (
        results_df.groupby("model")
        .agg(**{f"MRR@{top_k}": ("reciprocal_rank", "mean"), f"Recall@{top_k}": ("recall_at_k", "mean")})
        .reset_index()
        .rename(columns={"model": "מודל"})
    )
    st.dataframe(summary, hide_index=True, width="stretch")
    chart_col1, chart_col2 = st.columns(2)
    chart_col1.bar_chart(summary.set_index("מודל")[[f"MRR@{top_k}"]])
    chart_col2.bar_chart(summary.set_index("מודל")[[f"Recall@{top_k}"]])

    st.markdown("#### פירוט לפי שאילתה")
    id_to_section = {s["id"]: s for s in db.list_chunks()}
    for item in gold_items:
        relevant_ids = set(item.get("relevant_section_ids") or [])
        with st.expander(f"🔍 {item['query']}"):
            for row in per_query_rows:
                if row["query"] != item["query"]:
                    continue
                st.markdown(f"**{row['model']}** — RR = {row['reciprocal_rank']:.3f} | Recall@{top_k} = {row['recall_at_k']:.2f}")
                hits = [
                    {
                        "דירוג": rank,
                        "id": doc_id,
                        "רלוונטי": "✅" if doc_id in relevant_ids else "",
                        "סעיף": id_to_section.get(doc_id, {}).get("section_number", "?"),
                        "תצוגה מקדימה": (id_to_section.get(doc_id, {}).get("content") or "")[:100],
                    }
                    for rank, doc_id in enumerate(row["ranked_ids"], start=1)
                ]
                st.dataframe(pd.DataFrame(hits), hide_index=True, width="stretch")

    csv_df = results_df.copy()
    csv_df["relevant_section_ids"] = csv_df["relevant_section_ids"].apply(lambda ids: ",".join(map(str, ids)))
    csv_df["ranked_ids"] = csv_df["ranked_ids"].apply(lambda ids: ",".join(map(str, ids)))
    st.download_button(
        "⬇️ הורד תוצאות כ-CSV",
        csv_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"retrieval_eval_top{top_k}.csv",
        mime="text/csv",
        key="download_retrieval_csv",
    )


def render_retrieval_eval():
    st.subheader("הערכת אחזור (Retrieval Eval)")

    st.markdown("##### סט שאילתות זהב")
    gold_items = render_retrieval_gold_editor()

    st.divider()

    top_k = st.selectbox("top_k", [5, 10, 20], index=1, key="retrieval_top_k")

    if not gold_items:
        st.info("אין עדיין שאילתות בסט הזהב לאחזור. הוסיפו למעלה כדי להריץ הערכה.")

    if st.button("▶️ הרץ הערכה", key="run_retrieval_eval", disabled=not gold_items):
        st.session_state["retrieval_results"] = run_retrieval_evaluation(gold_items, top_k)
        st.session_state["retrieval_results_k"] = top_k
        st.session_state["retrieval_results_gold"] = gold_items

    if st.session_state.get("retrieval_results"):
        render_retrieval_results(
            st.session_state["retrieval_results"],
            st.session_state["retrieval_results_k"],
            st.session_state["retrieval_results_gold"],
        )


# ---------- טאב 4: שאלה חופשית ----------


def _sparse_search_scored(query: str, top_k: int) -> list[tuple[dict, float]]:
    bm25, sections = _build_bm25_index()
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(sections[i], scores[i]) for i in ranked]


def _dense_search_scored(query: str, top_k: int) -> list[tuple[dict, float]]:
    query_vector = _embed_query(query, EMBEDDING_MODEL)
    matches = vectors.search(query_vector, top_k)
    id_to_section = {s["id"]: s for s in db.list_chunks()}
    results = []
    for m in matches:
        try:
            section = id_to_section[int(m.id.removeprefix("section-"))]
        except (ValueError, KeyError):
            continue
        results.append((section, m.score))
    return results


def _generate_answer(client: genai.Client, query: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"סעיף {c['section_number']}: {c['content']}" for c in chunks)
    prompt = (
        "אתה עונה על שאלות לגבי תקנון לימודים אקדמי, בהתבסס אך ורק על הקטעים הבאים. "
        "אם התשובה לא מופיעה בקטעים, ציין זאת מפורשות.\n\n"
        f"קטעים:\n{context}\n\n"
        f"שאלה: {query}\n"
        "תשובה קצרה וברורה בעברית:"
    )
    response = client.models.generate_content(model=GENERATION_MODEL, contents=prompt)
    return response.text


def _overlap_ratio(query_tokens: set, text: str) -> float:
    if not query_tokens:
        return 0.0
    return len(query_tokens & set(_tokenize(text))) / len(query_tokens)


def _render_retrieval_column(title: str, query: str, client: genai.Client, search_fn) -> tuple[list, float]:
    st.markdown(f"##### {title}")
    start = time.perf_counter()
    hits = search_fn(query, 3)
    answer = _generate_answer(client, query, [c for c, _ in hits]) if hits else "לא נמצאו נתחים רלוונטיים."
    elapsed_ms = (time.perf_counter() - start) * 1000

    st.dataframe(
        pd.DataFrame([{"סעיף": c["section_number"], "ציון": round(float(score), 3)} for c, score in hits]),
        hide_index=True,
        width="stretch",
    )
    st.markdown(f"**תשובה:** {answer}")
    st.caption(f"זמן תגובה: {elapsed_ms:.0f} ms")
    return hits, elapsed_ms


def render_free_question():
    st.subheader("שאלה חופשית")
    query = st.text_input("הקלידו שאלה על התקנון", key="free_question_input")

    if st.button("שאל", key="free_question_ask") and query.strip():
        client = genai.Client(api_key=GEMINI_API_KEY)
        col_dense, col_bm25 = st.columns(2)
        with col_dense:
            dense_hits, _ = _render_retrieval_column(
                "אחזור לפי embeddings (cosine)", query, client, _dense_search_scored
            )
        with col_bm25:
            bm25_hits, _ = _render_retrieval_column("אחזור לפי BM25", query, client, _sparse_search_scored)

        st.divider()
        query_tokens = set(_tokenize(query))
        dense_overlap = _overlap_ratio(query_tokens, dense_hits[0][0]["content"]) if dense_hits else 0.0
        bm25_overlap = _overlap_ratio(query_tokens, bm25_hits[0][0]["content"]) if bm25_hits else 0.0
        if bm25_overlap >= dense_overlap:
            st.info(
                "עבור שאלה זו BM25 התאים טוב יותר לנתח המוביל, כצפוי כששאלה חוזרת על מונחים מדויקים "
                "מהטקסט (מספרים, שמות סעיפים, מונחים מוגדרים)."
            )
        else:
            st.info(
                "עבור שאלה זו האחזור לפי embeddings מצא נתח רלוונטי יותר על אף חפיפה מילולית נמוכה עם "
                "השאלה, כצפוי בשאלות מנוסחות מחדש (פרפרזה)."
            )


# ---------- דף ראשי ----------

st.set_page_config(page_title="מערכת התקנון", layout="wide")
st.markdown('<div dir="rtl">', unsafe_allow_html=True)
st.title("מערכת התקנון")

tab_status, tab_chunks_and_gold, tab_retrieval_eval, tab_free_question = st.tabs(
    ["מצב המערכת", "נתחים וסט זהב", "הערכת אחזור", "שאלה חופשית"]
)

with tab_status:
    try:
        db.init_db()
        db.count_sections()
        st.success("חיבור ל-Neon: ✅")
    except Exception as e:
        st.error(f"חיבור ל-Neon: ❌ ({e})")

    try:
        vectors.count_vectors()
        st.success("חיבור ל-Pinecone: ✅")
    except Exception as e:
        st.error(f"חיבור ל-Pinecone: ❌ ({e})")

    if GEMINI_API_KEY:
        st.success("מפתח Gemini: קיים ✅")
    else:
        st.error("מפתח Gemini: חסר ❌")

with tab_chunks_and_gold:
    sub_review, sub_gold = st.tabs(["סקירת נתחים", "בניית סט זהב"])
    with sub_review:
        render_chunk_review()
    with sub_gold:
        render_gold_set()

with tab_retrieval_eval:
    render_retrieval_eval()

with tab_free_question:
    render_free_question()

st.markdown("</div>", unsafe_allow_html=True)
