from pydantic import BaseModel
from rag_service.embedder import get_client
from rag_service.errors import LLMOutputError
from rag_service.prompts import COMMON, RAG_INSTRUCTIONS, build_context
from rag_service.schemas import RetrievedChunk
from rag_service.retriever import retrieve

MODEL = "gpt-4.1-mini"
NO_DATA = "В найденных материалах недостаточно данных для ответа."
DEFAULT_TOP_K = 2
MAX_DISTANCE = 0.60


class Evidence(BaseModel):
    chunk_id: str
    quote: str


class Answer(BaseModel):
    answer: str
    evidence: list[Evidence]

    @property
    def sources(self) -> list[str]:
        return list(dict.fromkeys(item.chunk_id for item in self.evidence))


def check_answer(draft: Answer, chunks: list[RetrievedChunk]) -> Answer:
    fallback = Answer(answer=NO_DATA, evidence=[])

    if not draft.answer.strip() or not draft.evidence:
        return fallback

    by_id = {c.chunk_id: c for c in chunks}
    verified = []

    for item in draft.evidence:
        quote = item.quote.strip()

        if not quote:
            return fallback

        source = by_id.get(item.chunk_id)

        if source is not None and quote in source.text:
            verified.append(item)
            continue

        doc_id = source.document_id if source is not None else item.chunk_id

        matches = [
            c for c in chunks
            if c.document_id == doc_id and quote in c.text
        ]

        if len(matches) != 1:
            return fallback

        verified.append(
            Evidence(chunk_id=matches[0].chunk_id, quote=quote)
        )

    return Answer(answer=draft.answer, evidence=verified)


def filter_relevant_chunks(
    chunks: list[RetrievedChunk],
    max_distance: float = MAX_DISTANCE,
) -> list[RetrievedChunk]:
    relevant = []

    for chunk in chunks:
        if chunk.distance <= max_distance:
            relevant.append(chunk)

    return relevant


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    client=None,
) -> Answer:
    if not chunks:
        return Answer(answer=NO_DATA, evidence=[])

    client = client or get_client()

    context = build_context(chunks)

    response = client.responses.parse(
        model=MODEL,
        instructions=RAG_INSTRUCTIONS,
        input=f"Вопрос\n{query}\n\nФрагменты справки\n{context}",
        text_format=Answer,
        temperature=0,
        max_output_tokens=900,
        store=False,
    )

    if response.status != "completed" or response.output_parsed is None:
        raise LLMOutputError(
            "Модель не вернула полный структурированный ответ", ""
        )

    return check_answer(response.output_parsed, chunks)


def ask(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    client=None,
) -> Answer:
    query = query.strip()
    chunks = retrieve(query, top_k=top_k)
    relevant = filter_relevant_chunks(chunks)
    return generate_answer(query, relevant, client=client)


def without_retrieval(query: str, *, client=None) -> str:
    client = client or get_client()

    response = client.responses.create(
        model=MODEL,
        instructions=COMMON,
        input=f"Вопрос\n{query.strip()}",
        temperature=0,
        max_output_tokens=900,
        store=False,
    )

    if response.status != "completed" or not response.output_text.strip():
        raise LLMOutputError(
            "Модель не вернула полный ответ для сравнения", ""
        )

    return response.output_text.strip()
