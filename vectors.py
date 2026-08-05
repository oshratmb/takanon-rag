"""Cloud vector index for takanon sections, backed by Pinecone."""
from pinecone import Pinecone, ServerlessSpec

from config import PINECONE_API_KEY, PINECONE_INDEX

DIMENSION = 768  # must match the embedding model's output size (e.g. Gemini text-embedding-004)
METRIC = "cosine"


def get_client() -> Pinecone:
    return Pinecone(api_key=PINECONE_API_KEY)


def init_index():
    """Create the index if it doesn't exist yet, then return a handle to it."""
    pc = get_client()
    if not pc.has_index(PINECONE_INDEX):
        pc.create_index(
            name=PINECONE_INDEX,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(PINECONE_INDEX)


def upsert_vector(vector_id: str, values: list[float], metadata: dict | None = None):
    index = init_index()
    index.upsert(vectors=[{"id": vector_id, "values": values, "metadata": metadata or {}}])


def delete_vector(vector_id: str):
    index = init_index()
    index.delete(ids=[vector_id])


def count_vectors() -> int:
    index = init_index()
    return index.describe_index_stats().get("total_vector_count", 0)


def search(query_vector: list[float], top_k: int):
    """Dense similarity search. Returns Pinecone's ranked match list (.id, .score, .metadata)."""
    index = init_index()
    result = index.query(vector=query_vector, top_k=top_k, include_metadata=True)
    return result.matches
