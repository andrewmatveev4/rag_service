from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from rag_service.embedder import EMBEDDING_MODEL, embed_texts


def test_embed_empty_input():
    with patch("rag_service.embedder.get_client") as mock_client:
        assert embed_texts([]) == []
        mock_client.assert_not_called()


def test_embed_preserves_order():
    client = Mock()

    client.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.3, 0.4]),
            SimpleNamespace(index=0, embedding=[0.1, 0.2]),
        ]
    )

    result = embed_texts(["first", "second"], client=client)

    assert result == [[0.1, 0.2], [0.3, 0.4]]

    client.embeddings.create.assert_called_once_with(
        model=EMBEDDING_MODEL,
        input=["first", "second"],
    )


def test_embed_batching():
    client = Mock()

    client.embeddings.create.side_effect = [
        SimpleNamespace(
            data=[
                SimpleNamespace(index=0, embedding=[0.1]),
                SimpleNamespace(index=1, embedding=[0.2]),
            ]
        ),
        SimpleNamespace(
            data=[
                SimpleNamespace(index=0, embedding=[0.3]),
            ]
        ),
    ]

    with patch("rag_service.embedder.EMBED_BATCH_SIZE", 2):
        result = embed_texts(["a", "b", "c"], client=client)

    assert result == [[0.1], [0.2], [0.3]]

    assert client.embeddings.create.call_args_list == [
        call(model=EMBEDDING_MODEL, input=["a", "b"]),
        call(model=EMBEDDING_MODEL, input=["c"]),
    ]
