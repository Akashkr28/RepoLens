import pytest

from repolens.retrieval.bm25 import average_length, encode_document, encode_query


def weight(text, term, avg_len):
    index = encode_query(term).indices[0]
    vector = encode_document(text, avg_len)
    return dict(zip(vector.indices, vector.values, strict=True)).get(index, 0.0)


def test_weight_matches_the_formula():
    # tf = 2, length = 4, average = 2: 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 2))
    assert weight("cat cat dog bird", "cat", 2) == pytest.approx(4.4 / 4.1)


def test_repeats_help_less_each_time():
    one, two, three = (weight("cat " * n + "x " * (9 - n), "cat", 9) for n in (1, 2, 3))
    assert one < two < three
    assert two - one > three - two


def test_longer_chunks_are_penalised():
    assert weight("cat dog", "cat", 5) > weight("cat dog" + " bird" * 10, "cat", 5)


def test_average_length():
    assert average_length(["cat dog", "cat dog bird fish"]) == 3


def test_repeated_query_terms_count_once():
    assert encode_query("cat cat").values == [1.0]
