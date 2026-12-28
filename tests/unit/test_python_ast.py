import pytest

from repolens.ingest.python_ast import find_regions

SOURCE = '''\
import os

LIMIT = 3


# Explains f.
@decorator
def f():
    def inner():
        pass


class A(Base):
    """Doc."""

    x = 1

    @property
    async def m(self):
        pass

    class B:
        def n(self): ...


print(LIMIT)
'''


def test_regions():
    regions = [(r.first, r.last, r.symbol) for r in find_regions(SOURCE)]
    assert regions == [
        (1, 5, None),
        (6, 10, "f"),
        (11, 12, None),
        (13, 17, "A"),
        (18, 20, "A.m"),
        (21, 21, "A"),
        (22, 22, "A.B"),
        (23, 23, "A.B.n"),
        (24, 27, None),
    ]


def test_every_line_belongs_to_exactly_one_region():
    lines = [n for r in find_regions(SOURCE) for n in range(r.first, r.last + 1)]
    assert lines == list(range(1, len(SOURCE.split("\n")) + 1))


@pytest.mark.parametrize("bad", ["def f(:", "x = 1\0", "a = 1\rb = 2"])
def test_unparseable_source_returns_none(bad):
    assert find_regions(bad) is None


def test_source_is_never_executed(tmp_path):
    target = tmp_path / "ran"
    find_regions(f"open({str(target)!r}, 'w').write('x')")
    assert not target.exists()
