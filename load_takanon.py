"""
טוען את תקנון הלימודים (data/takanon.pdf) לטבלת regulation_sections ב-Neon.

התהליך: קריאת ה-PDF עמוד-עמוד -> פיצול לסעיפים לפי המספור של התקנון עצמו (1, 1.1, 2...)
-> פיצול סעיפים ארוכים לנתחים (chunks) של עד ~800 תווים בלי לחתוך משפט -> סיכום כל נתח
ע"י מודל שפה -> טעינה ל-Neon (upsert, כך שהרצה חוזרת מעדכנת ולא משכפלת).
"""
import json
import re
import sys
import time
from pathlib import Path

from google import genai
from google.genai import types
from pypdf import PdfReader

import db
from config import GEMINI_API_KEY

PDF_PATH = Path(__file__).parent / "data" / "takanon.pdf"
MAX_CHUNK_CHARS = 800
OVERLAP_SENTENCES = 1
MODEL = "gemini-flash-lite-latest"  # ponytail: free-tier daily quota is per-model; gemini-flash-latest's current target (gemini-3.6-flash) caps at 20 req/day, the lite alias has more headroom
MAX_LLM_RETRIES = 3

# כותרות סעיף/פרק בתקנון: "1.1סעיף" ו-"— כללי1פרק" (המספר נדבק לצד המילה בגלל חילוץ טקסט RTL).
SECTION_RE = re.compile(r"^(\d{1,2}\.\d{1,2})סעיף\s*$", re.MULTILINE)
CHAPTER_RE = re.compile(r"[—-]\s*(.+?)(\d{1,2})פרק\s*$", re.MULTILINE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def extract_pages(pdf_path: Path) -> list[str]:
    reader = PdfReader(str(pdf_path))
    return [page.extract_text() or "" for page in reader.pages]


def build_full_text(pages: list[str]) -> tuple[str, list[int]]:
    """מאחד את כל העמודים לטקסט רציף, ושומר את מיקום ההתחלה של כל עמוד בטקסט המאוחד."""
    full_text = ""
    page_offsets = []
    for page_text in pages:
        page_offsets.append(len(full_text))
        full_text += page_text + "\n"
    return full_text, page_offsets


def page_for_offset(offset: int, page_offsets: list[int]) -> int:
    page_index = 0
    for i, start in enumerate(page_offsets):
        if start <= offset:
            page_index = i
        else:
            break
    return page_index + 1  # מספרי עמודים מתחילים מ-1


def extract_chapter_titles(full_text: str) -> dict[int, str]:
    """מוצא כותרות פרקים אמיתיות ומסנן אזכורים חוצי-טקסט כמו "ראה פרק 14" (שאינם כותרות),
    ע"י דרישה שמספרי הפרקים שמתקבלים יופיעו ברצף עולה 1, 2, 3...
    """
    titles: dict[int, str] = {}
    expected_next = 1
    for match in CHAPTER_RE.finditer(full_text):
        number = int(match.group(2))
        if number == expected_next:
            titles[number] = match.group(1).strip(" ,.")
            expected_next += 1
    return titles


def extract_sections(full_text: str, page_offsets: list[int]) -> list[dict]:
    chapter_titles = extract_chapter_titles(full_text)
    markers = list(SECTION_RE.finditer(full_text))
    sections = []
    for i, match in enumerate(markers):
        section_number = match.group(1)
        content_start = match.end()
        is_last = i + 1 >= len(markers)
        content_end = len(full_text) if is_last else markers[i + 1].start()
        raw = full_text[content_start:content_end]

        # אם הסעיף הבא פותח פרק חדש (X.1), כותרת הפרק החדש נופלת בתוך הטווח הזה - לחתוך אותה.
        next_starts_new_chapter = is_last or markers[i + 1].group(1).endswith(".1")
        if next_starts_new_chapter:
            chapter_match = CHAPTER_RE.search(raw)
            if chapter_match:
                raw = raw[: chapter_match.start()]

        content = re.sub(r"\s*\n\s*", " ", raw).strip()
        chapter_number = int(section_number.split(".")[0])
        sections.append(
            {
                "section_number": section_number,
                "chapter": chapter_titles.get(chapter_number, f"פרק {chapter_number}"),
                "content": content,
                "page": page_for_offset(match.start(), page_offsets),
            }
        )
    return sections


def split_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS, overlap_sentences: int = OVERLAP_SENTENCES) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    sentences = [s for s in SENTENCE_SPLIT_RE.split(text) if s]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for sentence in sentences:
        added_len = len(sentence) + 1
        if current and current_len + added_len > max_chars:
            chunks.append(" ".join(current).strip())
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_len = sum(len(s) + 1 for s in current)
        current.append(sentence)
        current_len += added_len
    if current:
        chunks.append(" ".join(current).strip())
    return chunks


def build_chunks(sections: list[dict]) -> list[dict]:
    chunks = []
    for section in sections:
        for idx, piece in enumerate(split_into_chunks(section["content"])):
            chunks.append(
                {
                    "section_number": section["section_number"],
                    "chapter": section["chapter"],
                    "content": piece,
                    "page": section["page"],
                    "chunk_index": idx,
                }
            )
    return chunks


def validate_chunk(chunk: dict, seen: set, log: list[str]) -> bool:
    key = (chunk["section_number"], chunk["chunk_index"])
    if not chunk["section_number"]:
        log.append(f"נתח ללא מספר סעיף בעמוד {chunk['page']}: דולג")
        return False
    if not chunk["content"].strip():
        log.append(f"סעיף {chunk['section_number']} נתח {chunk['chunk_index']}: טקסט ריק, דולג")
        return False
    if key in seen:
        log.append(f"סעיף {chunk['section_number']} נתח {chunk['chunk_index']}: כפילות, דולג")
        return False
    seen.add(key)
    return True


def summarize_chunk(client: genai.Client, chunk: dict, log: list[str]) -> dict | None:
    prompt = (
        "אתה מקבל קטע מתוך תקנון לימודים אקדמי.\n"
        f"מספר הסעיף: {chunk['section_number']}. הפרק: \"{chunk['chapter']}\".\n"
        "החזר אך ורק אובייקט JSON יחיד עם השדות section_number, chapter_title, summary "
        "(summary = תקציר קצר בעברית, משפט או שניים, של הטקסט). "
        "בלי טקסט חופשי, בלי גדרות markdown, בלי שום דבר מלבד ה-JSON עצמו.\n\n"
        f"הטקסט:\n{chunk['content']}"
    )

    response_text = None
    for attempt in range(1, MAX_LLM_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema={
                        "type": "OBJECT",
                        "properties": {
                            "section_number": {"type": "STRING"},
                            "chapter_title": {"type": "STRING"},
                            "summary": {"type": "STRING"},
                        },
                        "required": ["section_number", "chapter_title", "summary"],
                    },
                ),
            )
            response_text = response.text
            break
        except Exception as e:
            if attempt == MAX_LLM_RETRIES:
                log.append(f"סעיף {chunk['section_number']} נתח {chunk['chunk_index']}: שגיאת קריאה למודל - {e}")
                return None
            time.sleep(2 * attempt)

    try:
        data = json.loads(response_text)
    except (json.JSONDecodeError, TypeError):
        log.append(f"סעיף {chunk['section_number']} נתח {chunk['chunk_index']}: התשובה אינה JSON תקין, דולג")
        return None

    if not isinstance(data, dict):
        log.append(f"סעיף {chunk['section_number']} נתח {chunk['chunk_index']}: התשובה אינה אובייקט JSON, דולג")
        return None

    required = ("section_number", "chapter_title", "summary")
    if not all(isinstance(data.get(k), str) and data.get(k).strip() for k in required):
        log.append(f"סעיף {chunk['section_number']} נתח {chunk['chunk_index']}: שדה חסר או ריק בתשובת המודל, דולג")
        return None

    if data["section_number"].strip() != chunk["section_number"]:
        log.append(
            f"סעיף {chunk['section_number']} נתח {chunk['chunk_index']}: "
            f"מספר הסעיף שהמודל החזיר ({data['section_number']}) לא תואם, דולג"
        )
        return None

    return data


def main():
    if not GEMINI_API_KEY:
        print("שגיאה: GEMINI_API_KEY חסר ב-.env")
        sys.exit(1)
    if not PDF_PATH.exists():
        print(f"שגיאה: הקובץ לא נמצא: {PDF_PATH}")
        sys.exit(1)

    db.init_db()
    client = genai.Client(api_key=GEMINI_API_KEY)

    print(f"קורא את הקובץ {PDF_PATH.name}...")
    pages = extract_pages(PDF_PATH)
    full_text, page_offsets = build_full_text(pages)
    sections = extract_sections(full_text, page_offsets)
    chunks = build_chunks(sections)

    print(f"נמצאו {len(pages)} עמודים, {len(sections)} סעיפים ו-{len(chunks)} נתחים. מסכם וטוען ל-Neon...")

    log: list[str] = []
    seen: set = set()
    inserted = updated = skipped = 0

    for i, chunk in enumerate(chunks, start=1):
        if not validate_chunk(chunk, seen, log):
            skipped += 1
            continue

        # אם הנתח כבר נטען בהרצה קודמת והתוכן לא השתנה - לא שווה לבזבז עוד קריאת מודל עליו.
        existing = db.get_chunk_summary(chunk["section_number"], chunk["chunk_index"])
        if existing and existing["content"] == chunk["content"] and existing["summary"]:
            summary = existing["summary"]
        else:
            llm_result = summarize_chunk(client, chunk, log)
            if llm_result is None:
                skipped += 1
                continue
            summary = llm_result["summary"]

        was_inserted = db.upsert_chunk(
            section_number=chunk["section_number"],
            chapter=chunk["chapter"],
            content=chunk["content"],
            summary=summary,
            page=chunk["page"],
            chunk_index=chunk["chunk_index"],
        )
        if was_inserted:
            inserted += 1
        else:
            updated += 1

        if i % 10 == 0 or i == len(chunks):
            print(f"  התקדמות: {i}/{len(chunks)}")

    print("\nסיכום:")
    print(f"  עמודים שנקראו: {len(pages)}")
    print(f"  נתחים שנוצרו: {len(chunks)}")
    print(f"  נתחים שנוספו: {inserted}")
    print(f"  נתחים שעודכנו: {updated}")
    print(f"  נתחים שדולגו: {skipped}")

    if log:
        print(f"\nפירוט דילוגים ({len(log)}):")
        for line in log:
            print(f"  - {line}")


if __name__ == "__main__":
    main()
