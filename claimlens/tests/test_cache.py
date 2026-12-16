import pytest
from claimlens.utils.cache import lru_cache

def test_second_call_is_a_hit():
    calls = []
    @lru_cache(maxsize=2)
    def square(x):
        calls.append(x)
        return x * x
    assert square(3) == 9 and square(3) == 9
    assert calls == [3]
    assert (square.hits, square.misses) == (1, 1)

def test_least_recently_used_is_evicted():
    @lru_cache(maxsize=2)
    def ident(x):
        return x
    ident(1); ident(2); ident(1)   # 1 is now most recent
    ident(3)                       # evicts 2, not 1
    keys = [k[0][0] for k in ident.cache]
    assert keys == [1, 3]

def test_keeps_function_metadata():
    @lru_cache(maxsize=2)
    def documented(x):
        """Docs survive."""
        return x
    assert documented.__name__ == "documented"
    assert documented.__doc__ == "Docs survive."

def test_kwargs_are_part_of_the_key():
    @lru_cache(maxsize=4)
    def f(x, *, scale=1):
        return x * scale
    assert f(2) == 2 and f(2, scale=10) == 20

def test_invalid_maxsize():
    with pytest.raises(ValueError):
        lru_cache(maxsize=0)
