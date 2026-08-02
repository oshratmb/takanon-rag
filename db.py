"""Storage for takanon regulation sections, backed by Neon (Postgres)."""
import psycopg2
import psycopg2.extras

from config import DATABASE_URL

TABLE = """
CREATE TABLE IF NOT EXISTS regulation_sections (
    id SERIAL PRIMARY KEY,
    section_number TEXT NOT NULL,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    chapter TEXT,
    content TEXT NOT NULL,
    summary TEXT,
    page INTEGER,
    version INTEGER NOT NULL DEFAULT 1,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Migration for tables created before chunk_index/summary/page existed (pre-chunking schema).
MIGRATE = """
ALTER TABLE regulation_sections ADD COLUMN IF NOT EXISTS chunk_index INTEGER NOT NULL DEFAULT 0;
ALTER TABLE regulation_sections ADD COLUMN IF NOT EXISTS summary TEXT;
ALTER TABLE regulation_sections ADD COLUMN IF NOT EXISTS page INTEGER;
ALTER TABLE regulation_sections DROP CONSTRAINT IF EXISTS regulation_sections_section_number_key;
"""

ADD_UNIQUE = """
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'regulation_sections_section_chunk_key'
    ) THEN
        ALTER TABLE regulation_sections
            ADD CONSTRAINT regulation_sections_section_chunk_key UNIQUE (section_number, chunk_index);
    END IF;
END $$;
"""


def get_connection():
    return psycopg2.connect(DATABASE_URL)


def init_db():
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(TABLE)
        cur.execute(MIGRATE)
        cur.execute(ADD_UNIQUE)


def upsert_section(section_number: str, chapter: str, content: str):
    """Insert a new section, or update it (bumping version) if it already exists."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO regulation_sections (section_number, chapter, content)
            VALUES (%s, %s, %s)
            ON CONFLICT (section_number, chunk_index) DO UPDATE
                SET chapter = EXCLUDED.chapter,
                    content = EXCLUDED.content,
                    version = regulation_sections.version + 1,
                    updated_at = now()
            """,
            (section_number, chapter, content),
        )


def upsert_chunk(section_number: str, chapter: str, content: str, summary: str, page: int, chunk_index: int) -> bool:
    """Insert or update one chunk. Returns True if a new row was inserted, False if an existing one was updated."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO regulation_sections (section_number, chapter, content, summary, page, chunk_index)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (section_number, chunk_index) DO UPDATE
                SET chapter = EXCLUDED.chapter,
                    content = EXCLUDED.content,
                    summary = EXCLUDED.summary,
                    page = EXCLUDED.page,
                    version = regulation_sections.version + 1,
                    updated_at = now()
            RETURNING (xmax = 0) AS inserted
            """,
            (section_number, chapter, content, summary, page, chunk_index),
        )
        return cur.fetchone()[0]


def get_chunk_summary(section_number: str, chunk_index: int):
    """Returns {content, summary} for an existing chunk, or None if it hasn't been loaded yet."""
    with get_connection() as conn, conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            "SELECT content, summary FROM regulation_sections WHERE section_number = %s AND chunk_index = %s",
            (section_number, chunk_index),
        )
        return cur.fetchone()


def get_section(section_number: str):
    with get_connection() as conn, conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT * FROM regulation_sections WHERE section_number = %s", (section_number,))
        return cur.fetchone()


def delete_section(section_number: str):
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM regulation_sections WHERE section_number = %s", (section_number,))


def count_sections() -> int:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM regulation_sections")
        return cur.fetchone()[0]
