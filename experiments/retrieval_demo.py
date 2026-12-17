from rag_service.retriever import retrieve


QUESTIONS = [
    "Когда мне вернут деньги?",
    "Сколько стоит подписка для команды?",
    "Будет ли дешевле, если оплатить сразу за год?",
    "Приложение вылетает при загрузке фотографии",
    "Как выгрузить задачи в CSV?",
    "Можно ли авторизоваться через SAML?",
    "Сколько ждать ответа от поддержки?",
    "Какие ограничения у публичного API?",
]


for question in QUESTIONS:
    print("=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)

    results = retrieve(question, top_k=3)

    for rank, chunk in enumerate(results, start=1):
        print(f"\n#{rank}")
        print(f"Source: {chunk.source_name}")
        print(f"Chunk: {chunk.chunk_id}")
        print(f"Distance: {chunk.distance:.4f}")
        print(f"Text: {chunk.text}")
