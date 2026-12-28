"""Split text into BM25 terms, treating code identifiers specially.

An identifier yields itself plus its parts, so an exact name matches strongly and a partial
name still matches:

    fastapi.HTTPException -> fastapi.httpexception, fastapi, httpexception, http, exception
"""

import re

DOTTED_WORD = re.compile(r"\w+(?:\.\w+)*")
# "HTTPException2" -> HTTP, Exception, 2
NAME_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[^\WA-Z\d_]+|\d+")

STOPWORDS = frozenset(
    """
    a an and are as at be but by can do does for from how i if in into is it its of on or s so t
    that the their then there these this to was what when where which why will with you your
    """.split()  # noqa: SIM905
)


def tokenize(text: str) -> list[str]:
    terms: list[str] = []
    for match in DOTTED_WORD.finditer(text):
        dotted = match[0]
        names = dotted.split(".")
        if len(names) > 1:
            terms.append(dotted.lower())
        for name in names:
            terms += _name_terms(name)
    return [term for term in terms if term not in STOPWORDS]


def _name_terms(name: str) -> list[str]:
    whole = name.lower()
    parts = [part.lower() for part in NAME_PART.findall(name)]
    return [whole] if parts == [whole] else [whole, *parts]
