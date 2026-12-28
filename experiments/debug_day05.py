"""Run from the project root: python -m experiments.debug_day05."""

from unittest.mock import patch

from rag_service import rag_pipeline as pipeline

QUESTIONS = [
    "Когда мне вернут деньги?",
    "Приложение вылетает при загрузке фотографии. Что делать?",
]


def diagnose(query: str) -> None:
    print("\nQUESTION:", query, flush=True)
    chunks = pipeline.retrieve(query, top_k=3)
    if not chunks:
        print("EMPTY RETRIEVAL")
        return

    texts = {chunk.chunk_id: chunk.text for chunk in chunks}
    for chunk in chunks:
        print("CHUNK:", chunk.chunk_id, chunk.distance, repr(chunk.text))

    # wraps runs the real validator and records its input from this same generation.
    with patch.object(pipeline, "check_answer", wraps=pipeline.check_answer) as check:
        result = pipeline.generate_answer(query, chunks)

    if check.called:
        args, kwargs = check.call_args
        draft = args[0] if args else kwargs["draft"]
        print("DRAFT:", draft.model_dump_json(indent=2))
        if not draft.answer.strip():
            print("EMPTY ANSWER")
        if not draft.evidence:
            print("EMPTY EVIDENCE")
        for item in draft.evidence:
            text = texts.get(item.chunk_id)
            quote = item.quote.strip()
            if text is None:
                print("UNKNOWN CHUNK:", item.chunk_id)
            elif not quote:
                print("EMPTY QUOTE:", item.chunk_id)
            elif quote not in text:
                print("QUOTE MISMATCH:", item.chunk_id, repr(quote))
            else:
                print("QUOTE OK:", item.chunk_id)
    else:
        print("VALIDATOR NOT CALLED")
    print("FINAL:", result.answer)
    print("SOURCES:", result.sources)


if __name__ == "__main__":
    for question in QUESTIONS:
        diagnose(question)
