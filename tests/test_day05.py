from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from rag_service.prompts import build_context
from rag_service.rag_pipeline import (
    NO_DATA, Answer, Evidence, ask, check_answer, generate_answer, without_retrieval,
)
from rag_service.schemas import RetrievedChunk


def make_chunk(index, text):
    return RetrievedChunk(
        document_id="02_discounts", source_name="02_discounts.txt",
        chunk_id=f"02_discounts:{index}", chunk_index=index, text=text, distance=0.5,
    )


CHUNKS = [make_chunk(2, "Пересчёта нет."), make_chunk(0, "Скидка за год 15%.")]
QUERY = "Есть ли скидка за год?"


def test_context_keeps_order_ids_and_text():
    assert build_context(CHUNKS) == (
        "[02_discounts:2]\nПересчёта нет.\n\n[02_discounts:0]\nСкидка за год 15%."
    )


def test_context_empty():
    assert build_context([]) == ""


def test_empty_search_skips_generation():
    client = Mock()
    result = generate_answer(QUERY, [], client=client)
    assert result.answer == NO_DATA
    assert result.sources == []
    client.responses.parse.assert_not_called()


def test_answer_uses_second_chunk():
    client = Mock()
    evidence = Evidence(chunk_id="02_discounts:0", quote="Скидка за год 15%.")
    client.responses.parse.return_value = SimpleNamespace(
        status="completed", output_parsed=Answer(answer="15%", evidence=[evidence])
    )
    with patch("rag_service.rag_pipeline.retrieve", return_value=CHUNKS) as search:
        result = ask(f"  {QUERY}  ", top_k=2, client=client)
    search.assert_called_once_with(QUERY, top_k=2)
    sent = client.responses.parse.call_args.kwargs
    assert QUERY in sent["input"]
    assert build_context(CHUNKS) in sent["input"]
    assert sent["text_format"] is Answer
    assert result.sources == ["02_discounts:0"]
    assert result.answer == "15%"


@pytest.mark.parametrize("source,quote", [
    ("unknown:0", "Скидка за год 15%."),
    ("02_discounts:0", "Скидка за год 90%."),
    ("02_discounts:0", "  "),
])
def test_bad_evidence(source, quote):
    evidence = Evidence(chunk_id=source, quote=quote)
    result = check_answer(Answer(answer="Да", evidence=[evidence]), CHUNKS)
    assert result.answer == NO_DATA
    assert result.sources == []


def test_no_sources():
    result = check_answer(Answer(answer="Да", evidence=[]), CHUNKS)
    assert result.answer == NO_DATA
    assert result.sources == []


def test_baseline_does_not_search():
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(
        status="completed", output_text="Не знаю"
    )
    with patch("rag_service.rag_pipeline.retrieve") as search:
        assert without_retrieval(QUERY, client=client) == "Не знаю"
    search.assert_not_called()
    assert client.responses.create.call_args.kwargs["input"] == f"Вопрос\n{QUERY}"


def hit(doc, index, text):
    return RetrievedChunk(
        document_id=doc, source_name=f"{doc}.txt", chunk_id=f"{doc}:{index}",
        chunk_index=index, text=text, distance=0.5,
    )


def test_recover_document_id_in_refund():
    first = "Деньги возвращаются полностью, на ту же карту, в течение 10 рабочих дней."
    second = "Годовую подписку можно вернуть в течение 14 дней с момента первой оплаты."
    chunks = [hit("03_refunds", 0, f"Возврат денег {second} {first}")]
    draft = Answer(
        answer="В течение 10 рабочих дней.",
        evidence=[Evidence(chunk_id="03_refunds", quote=q) for q in (first, second)],
    )
    result = check_answer(draft, chunks)
    assert result.answer == draft.answer
    assert result.sources == ["03_refunds:0"]
    assert [item.chunk_id for item in result.evidence] == ["03_refunds:0"] * 2
    assert draft.evidence[0].chunk_id == "03_refunds"


def test_recover_cache_quote_without_moving_the_other_quote():
    doc = "04_mobile_app_troubleshooting"
    cache = "Clear the app cache: Profile → Settings → Storage → Clear cache."
    logs = "If the problem persists, send the crash report from Profile → Help → Send logs."
    chunks = [hit(doc, 1, f"4. {cache} Your"), hit(doc, 2, f"cache: Profile → Settings. {logs}")]
    draft = Answer(
        answer="Очистите кэш и при необходимости отправьте отчёт.",
        evidence=[Evidence(chunk_id=f"{doc}:2", quote=q) for q in (cache, logs)],
    )
    result = check_answer(draft, chunks)
    assert result.sources == [f"{doc}:1", f"{doc}:2"]
    assert [item.quote for item in result.evidence] == [cache, logs]


def test_ambiguous_document_id_fails_closed():
    chunks = [hit("doc", 0, "A shared phrase"), hit("doc", 1, "shared phrase B")]
    draft = Answer(answer="X", evidence=[Evidence(chunk_id="doc", quote="shared phrase")])
    assert check_answer(draft, chunks) == Answer(answer=NO_DATA, evidence=[])


def test_precise_reference_survives_overlap():
    chunks = [hit("doc", 0, "A shared phrase"), hit("doc", 1, "shared phrase B")]
    draft = Answer(answer="X", evidence=[Evidence(chunk_id="doc:1", quote="shared phrase")])
    assert check_answer(draft, chunks) == draft


def test_never_move_quote_to_another_document():
    chunks = [hit("one", 0, "AAA"), hit("two", 0, "BBB")]
    draft = Answer(answer="X", evidence=[Evidence(chunk_id="one:0", quote="BBB")])
    assert check_answer(draft, chunks) == Answer(answer=NO_DATA, evidence=[])


def test_one_missing_quote_rejects_whole_answer():
    draft = Answer(answer="X", evidence=[
        Evidence(chunk_id="02_discounts:0", quote="Скидка за год 15%."),
        Evidence(chunk_id="02_discounts:2", quote="Неверная цитата"),
    ])
    assert check_answer(draft, CHUNKS) == Answer(answer=NO_DATA, evidence=[])
