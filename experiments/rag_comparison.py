from rag_service.rag_pipeline import ask, without_retrieval


QUESTIONS = [
    "Когда мне вернут деньги?",
    "Сколько стоит тариф Команда?",
    "Будет ли дешевле, если оплатить сразу за год?",
    "Приложение вылетает при загрузке фотографии. Что делать?",
    "Как выгрузить задачи в CSV?",
    "Можно ли авторизоваться через SAML?",
    "Сколько ждать ответа от поддержки?",
    "Какие ограничения у публичного API?",
    "Есть ли скидка в честь дня рождения?",
    "Будет ли дешевле, если оплатить сразу за два года?",
]


def main():
    for index, query in enumerate(QUESTIONS, start=1):
        print("=" * 70)
        print(f"QUESTION {index}: {query}")
        print("=" * 70)

        baseline = without_retrieval(query)
        rag = ask(query)

        print(f"\nWITHOUT RAG: {baseline}")
        print(f"\nWITH RAG: {rag.answer}")
        print(f"\nSOURCES: {rag.sources}")

        for item in rag.evidence:
            print(f"QUOTE: {item.quote}")

        print()


if __name__ == "__main__":
    main()
