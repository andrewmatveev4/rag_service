from unittest.mock import patch
from types import SimpleNamespace
from rag_service.schemas import RetrievedChunk

import pytest

from rag_service.retriever import retrieve


@pytest.mark.parametrize("query", ["", " ", "\n", "\t"])
def test_retrieve_empty_query(query):
    with patch("rag_service.retriever.embed_texts") as mock_embed:
        with pytest.raises(ValueError, match="Query is empty"):
            retrieve(query)

        mock_embed.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, -10])
def test_retrieve_invalid_top_k(top_k):
    with patch("rag_service.retriever.embed_texts") as mock_embed:
        with pytest.raises(ValueError, match="top_k must be positive"):
            retrieve("test query", top_k=top_k)

        mock_embed.assert_not_called()


def test_retrieve_success():
    vector = [0.1, 0.2, 0.3]

    fake_object = SimpleNamespace(
        properties={
            "document_id": "03_refunds",
            "source_name": "03_refunds.txt",
            "chunk_id": "03_refunds:0",
            "chunk_index": 0,
            "text": "Деньги возвращаются в течение 10 рабочих дней.",
        },
        metadata=SimpleNamespace(distance=0.5074),
    )

    with (
        patch("rag_service.retriever.embed_texts") as mock_embed,
        patch("rag_service.retriever.connect") as mock_connect,
        patch("rag_service.retriever.ensure_collection") as mock_ensure,
    ):
        mock_embed.return_value = [vector]

        collection = mock_ensure.return_value

        collection.query.near_vector.return_value = SimpleNamespace(
            objects=[fake_object]
        )

        results = retrieve("  Когда вернут деньги?  ", top_k=1)

        mock_embed.assert_called_once_with(["Когда вернут деньги?"])

        mock_ensure.assert_called_once_with(
            mock_connect.return_value.__enter__.return_value
        )

        collection.query.near_vector.assert_called_once()

        kwargs = collection.query.near_vector.call_args.kwargs

        assert kwargs["near_vector"] == vector
        assert kwargs["limit"] == 1
        assert kwargs["return_metadata"].distance is True

        assert len(results) == 1
        assert isinstance(results[0], RetrievedChunk)
        assert results[0].chunk_id == "03_refunds:0"
        assert results[0].source_name == "03_refunds.txt"
        assert results[0].distance == pytest.approx(0.5074)
        assert results[0].text == fake_object.properties["text"]


def test_retrieve_no_results():
    vector = [0.1, 0.2, 0.3]

    with (
        patch("rag_service.retriever.embed_texts") as mock_embed,
        patch("rag_service.retriever.connect"),
        patch("rag_service.retriever.ensure_collection") as mock_ensure,
    ):
        mock_embed.return_value = [vector]

        collection = mock_ensure.return_value

        collection.query.near_vector.return_value = SimpleNamespace(
            objects=[]
        )

        results = retrieve("test query")

        assert results == []
