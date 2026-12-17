from weaviate.classes.query import MetadataQuery

from rag_service.embedder import embed_texts
from rag_service.schemas import RetrievedChunk
from rag_service.weaviate_store import connect, ensure_collection


def retrieve(query: str, top_k: int = 3) -> list[RetrievedChunk]:
    query = query.strip()

    if not query:
        raise ValueError("Query is empty")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    vector = embed_texts([query])[0]

    with connect() as client:
        collection = ensure_collection(client)

        response = collection.query.near_vector(
            near_vector=vector,
            limit=top_k,
            return_metadata=MetadataQuery(distance=True),
        )

    return [
        RetrievedChunk(
            **obj.properties,
            distance=obj.metadata.distance,
        )
        for obj in response.objects
    ]
