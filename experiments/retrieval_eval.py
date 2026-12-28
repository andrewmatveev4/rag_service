"""День 6. Запуск из корня проекта: python -m experiments.retrieval_eval"""

from rag_service.retriever import retrieve


# Для каждого вопроса отмечен один чанк с ключевым фактом.
# Остальные чанки тоже могут быть полезны. Их оцениваем по тексту.
ANSWERABLE = {
    "Когда мне вернут деньги?": "03_refunds:0",
    "Сколько стоит подписка для команды?": "01_tariffs:0",
    "Будет ли дешевле, если оплатить сразу за год?": "02_discounts:0",
    "Приложение вылетает при загрузке фотографии": "04_mobile_app_troubleshooting:0",
    "Как выгрузить задачи в CSV?": "05_export:0",
    "Можно ли авторизоваться через SAML?": "06_security:0",
    "Сколько ждать ответа от поддержки?": "07_support:0",
    "Какие ограничения у публичного API?": "08_integrations:1",
}

# В базе есть похожая тема, но нет ответа именно на эти условия.
NEAR = [
    "Есть ли скидка в честь дня рождения?",
    "Будет ли дешевле, если оплатить сразу за два года?",
    "Сколько стоит тариф Команда в японских иенах?",
]

OFF_TOPIC = [
    "Сколько спутников у Марса?",
    "Как испечь шарлотку с яблоками?",
    "Кто написал роман «Мастер и Маргарита»?",
]


def collect():
    results = {}
    groups = [
        ("Есть ответ", ANSWERABLE),
        ("Похожая тема", NEAR),
        ("Вне темы", OFF_TOPIC),
    ]
    for group, questions in groups:
        print(f"\n--- {group} ---")
        for query in questions:
            chunks = retrieve(query, top_k=3)
            results[query] = chunks
            print(query)
            for chunk in chunks:
                mark = "*" if chunk.chunk_id == ANSWERABLE.get(query) else " "
                print(f" {mark} {chunk.distance:.4f}  {chunk.chunk_id}")
            if not chunks:
                print("   Пустая выдача")
    return results


def compare(results, k, limit):
    kept = {}
    for query, chunks in results.items():
        kept[query] = [
            chunk for chunk in chunks[:k]
            if limit is None or chunk.distance <= limit
        ]

    hits = sum(
        any(chunk.chunk_id == expected for chunk in kept[query])
        for query, expected in ANSWERABLE.items()
    )
    near_empty = sum(not kept[query] for query in NEAR)
    off_empty = sum(not kept[query] for query in OFF_TOPIC)
    total = sum(len(chunks) for chunks in kept.values())
    return hits, near_empty, off_empty, total


def main():
    results = collect()
    print("\n* — чанк с ключевым фактом")
    print("k | порог | факт найден | пусто по похожим | пусто вне темы | всего чанков")
    for k in (1, 2, 3):
        for limit in (None, 0.50, 0.55, 0.60, 0.65, 0.70):
            hits, near, off, total = compare(results, k, limit)
            label = "нет" if limit is None else f"{limit:.2f}"
            print(
                f"{k} | {label:>5} | {hits:>5}/{len(ANSWERABLE)}     |"
                f" {near:>8}/{len(NEAR)}       | {off:>7}/{len(OFF_TOPIC)}      | {total:>5}"
            )


if __name__ == "__main__":
    main()
