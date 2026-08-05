"""
מטמיע (embed) את הסעיפים מ-Neon לתוך אותו אינדקס Pinecone שכבר בשימוש,
כך שהאחזור (retrieval) יעבוד גם מול המידע המובנה שב-Neon.

מתחבר לאינדקס הקיים (PINECONE_INDEX) בלי ליצור אינדקס חדש, ומטמיע בעזרת
אותו מודל/מימד שכבר מוגדרים ב-vectors.py (DIMENSION).

עצירה וחזרה: כל סעיף שהוטמע בהצלחה מסומן embedded=true ב-Neon, כך שהרצה
חוזרת ממשיכה מהמקום שנעצר בו ולא מטמיעה שוב את מה שכבר נטען (וגם אם כן -
ה-upsert ל-Pinecone נעשה לפי id קבוע, אז לעולם לא נוצרת כפילות, רק עדכון).
"""
import logging
import sys
import time

from google import genai
from google.genai import types

import db
import vectors
from config import DATABASE_URL, EMBEDDING_MODEL, GEMINI_API_KEY, PINECONE_API_KEY, PINECONE_INDEX

DOC_ID = "takanon"  # מסמך יחיד בפרויקט הזה; קבוע במקום עמודה נפרדת ב-Neon
BATCH_SIZE = 100
MAX_RETRIES = 3

logging.basicConfig(level=logging.INFO, format="%(asctime)s [add_to_pinecone] %(message)s")
log = logging.getLogger("add_to_pinecone")


def embed_batch(client: genai.Client, texts: list[str]) -> list[list[float]]:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(output_dimensionality=vectors.DIMENSION),
            )
            return [e.values for e in response.embeddings]
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            wait = 2**attempt
            log.warning("שגיאה בהטמעה (ניסיון %d/%d): %s - ממתין %ds", attempt, MAX_RETRIES, e, wait)
            time.sleep(wait)


def upsert_with_retry(index, vectors_batch: list[dict]) -> bool:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            index.upsert(vectors=vectors_batch)
            return True
        except Exception as e:
            if attempt == MAX_RETRIES:
                log.error("נכשל upsert ל-Pinecone: %s", e)
                return False
            wait = 2**attempt
            log.warning("שגיאת Pinecone (ניסיון %d/%d): %s - ממתין %ds", attempt, MAX_RETRIES, e, wait)
            time.sleep(wait)
    return False


def main():
    missing = [
        name
        for name, value in [
            ("DATABASE_URL", DATABASE_URL),
            ("PINECONE_API_KEY", PINECONE_API_KEY),
            ("PINECONE_INDEX", PINECONE_INDEX),
            ("EMBEDDING_MODEL", EMBEDDING_MODEL),
        ]
        if not value
    ]
    if missing:
        log.error("חסרים ב-.env: %s", ", ".join(missing))
        sys.exit(1)

    db.init_db()
    index = vectors.init_index()  # מתחבר לאינדקס הקיים, לא יוצר אינדקס חדש
    client = genai.Client(api_key=GEMINI_API_KEY)

    rows = db.get_unembedded_sections()
    log.info("נמצאו %d סעיפים שטרם הוטמעו", len(rows))

    upserted = 0
    skipped = 0

    for batch_start in range(0, len(rows), BATCH_SIZE):
        batch = rows[batch_start : batch_start + BATCH_SIZE]

        valid_rows = []
        for row in batch:
            if (row["content"] or "").strip():
                valid_rows.append(row)
            else:
                log.warning("סעיף %s (id=%s): טקסט ריק, דולג", row["section_number"], row["id"])
                skipped += 1

        if not valid_rows:
            continue

        try:
            embeddings = embed_batch(client, [row["content"] for row in valid_rows])
        except Exception as e:
            log.error("נכשלה הטמעה עבור batch שמתחיל ב-id=%s: %s - כל הבאצ' דולג", valid_rows[0]["id"], e)
            skipped += len(valid_rows)
            continue

        vectors_batch = [
            {
                "id": f"section-{row['id']}",
                "values": embedding,
                "metadata": {
                    "doc_id": DOC_ID,
                    "section_title": row["section_title"] or "",
                    "page_number": row["page_number"],
                    "source": "neon",
                },
            }
            for row, embedding in zip(valid_rows, embeddings)
        ]

        if upsert_with_retry(index, vectors_batch):
            db.mark_embedded([row["id"] for row in valid_rows])
            upserted += len(vectors_batch)
            log.info("הועלו %d/%d סעיפים עד כה", upserted, len(rows))
        else:
            skipped += len(vectors_batch)

    log.info("=" * 40)
    log.info("סיכום: שורות שנקראו=%d, וקטורים שהועלו=%d, דולגו=%d", len(rows), upserted, skipped)


if __name__ == "__main__":
    main()
