import pytest

from deerflow.community.ragflow.formatting import normalize_retrieval_result


@pytest.mark.parametrize("keyword", [" ", "\t\n", 42, True, ["bad"], {"bad": "title"}, None, ""])
@pytest.mark.parametrize("aggregate_title", ["Real title", None, " ", 42])
def test_ragflow_title_fallback(keyword, aggregate_title):
    result = normalize_retrieval_result({"chunks": [{"content": "Evidence", "document_id": "doc", "document_keyword": keyword}], "doc_aggs": [{"doc_id": "doc", "doc_name": aggregate_title}]}, dataset_names_by_id={})
    source = result.hits[0].source
    if aggregate_title == "Real title":
        assert source is not None
        assert source.title == "Real title"
    else:
        assert source is None


def test_ragflow_valid_chunk_title_has_priority():
    result = normalize_retrieval_result({"chunks": [{"content": "Evidence", "document_id": "doc", "document_keyword": " Chunk title "}], "doc_aggs": [{"doc_id": "doc", "doc_name": "Aggregate title"}]}, dataset_names_by_id={})
    assert result.hits[0].source.title == "Chunk title"
