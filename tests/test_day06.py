"""День 6. Проверки фильтра и передачи контекста в модель без сетевых вызовов."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag_service.rag_pipeline import NO_DATA, Answer, Evidence, ask, filter_relevant_chunks
from rag_service.schemas import RetrievedChunk


def make_chunk(distance: float, index: int = 0, text: str = "Тестовый текст") -> RetrievedChunk:
    return RetrievedChunk(
        document_id="test",
        source_name="test.txt",
        chunk_id=f"test:{index}",
        chunk_index=index,
        text=text,
        distance=distance,
    )


def test_filter_relevant_chunks():
    first = make_chunk(0.30, 0)
    second = make_chunk(0.55, 1)
    chunks = [first, second, make_chunk(0.75, 2), make_chunk(0.90, 3)]

    result = filter_relevant_chunks(chunks, max_distance=0.60)

    assert result == [first, second]


def test_filter_all_irrelevant():
    chunks = [make_chunk(0.75, 0), make_chunk(0.90, 1)]

    assert filter_relevant_chunks(chunks, max_distance=0.60) == []


def test_filter_empty_input():
    assert filter_relevant_chunks([]) == []


def test_filter_includes_exact_boundary():
    on_limit = make_chunk(0.60, 0)
    above_limit = make_chunk(0.6001, 1)

    result = filter_relevant_chunks([on_limit, above_limit])

    assert result == [on_limit]


def test_filter_respects_custom_limit():
    chunk = make_chunk(0.55)

    assert filter_relevant_chunks([chunk], max_distance=0.50) == []


def test_ask_skips_generation_for_weak_context():
    query = "Сколько спутников у Марса?"
    chunks = [make_chunk(0.8101, 0), make_chunk(0.8167, 1)]
    client = Mock()

    # Поиск вернул два фрагмента. Оба должны отсеяться до генерации.
    with patch("rag_service.rag_pipeline.retrieve", return_value=chunks) as search:
        result = ask(query, client=client)

    search.assert_called_once_with(query, top_k=2)
    assert result.answer == NO_DATA
    assert result.sources == []
    client.responses.parse.assert_not_called()


def test_ask_sends_only_relevant_context():
    query = "Когда мне вернут деньги?"
    useful = make_chunk(0.5074, 0, "Деньги возвращаются в течение 10 рабочих дней.")
    noise = make_chunk(0.6425, 1, "Пересчёта за прошлые месяцы не будет.")
    client = Mock()
    draft = Answer(
        answer="В течение 10 рабочих дней.",
        evidence=[Evidence(chunk_id=useful.chunk_id, quote=useful.text)],
    )
    client.responses.parse.return_value = SimpleNamespace(status="completed", output_parsed=draft)

    with patch("rag_service.rag_pipeline.retrieve", return_value=[useful, noise]):
        result = ask(query, client=client)

    # Проверяем сам запрос к модели. По одному ответу нельзя узнать, что она видела.
    client.responses.parse.assert_called_once()
    prompt = client.responses.parse.call_args.kwargs["input"]
    assert useful.text in prompt
    assert noise.text not in prompt
    assert result.answer == draft.answer
    assert result.sources == [useful.chunk_id]
