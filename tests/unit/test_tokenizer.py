import pytest

from repolens.retrieval.tokenizer import tokenize


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("response_model", ["response_model", "response", "model"]),
        ("getUserName", ["getusername", "get", "user", "name"]),
        ("HTTPException", ["httpexception", "http", "exception"]),
        ("APIRouter", ["apirouter", "api", "router"]),
        ("MAX_SIZE", ["max_size", "max", "size"]),
        ("__init__", ["__init__", "init"]),
        ("tutorial001", ["tutorial001", "tutorial", "001"]),
        ("os.path", ["os.path", "os", "path"]),
        (
            "fastapi.APIRouter",
            ["fastapi.apirouter", "fastapi", "apirouter", "api", "router"],
        ),
        ("docs/index.md", ["docs", "index.md", "index", "md"]),
        ("Use Depends().", ["use", "depends"]),
        ("How do I use the router?", ["use", "router"]),
        ("café ÜberName", ["café", "übername", "über", "name"]),
        ("what is this", []),
        ("", []),
    ],
)
def test_terms(text, terms):
    assert tokenize(text) == terms


@pytest.mark.parametrize("query", ["response model", "response_model", "responseModel"])
def test_spelling_styles_share_terms(query):
    assert {"response", "model"} <= set(tokenize(query)) & set(tokenize("response_model=Item"))
