from collections import OrderedDict
from functools import wraps


def lru_cache(maxsize: int = 128):
    """A decorator that implements a Least Recently Used (LRU) cache for a function."""

    if maxsize < 1:
        raise ValueError("maxsize must be at least 1")
    cache = OrderedDict()
    hits, misses = 0, 0
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            nonlocal hits, misses, cache
            # creating a cache key from args and kwargs
            key = (args, tuple(sorted(kwargs.items())))

            if key in cache:
                cache.move_to_end(key)
                wrapper.hits += 1
                return cache[key]
            else:
                wrapper.misses += 1
                result = func(*args, **kwargs)
                cache[key] = result
                if len(cache) > maxsize:
                    cache.popitem(last=False)
                return result
        wrapper.hits = hits
        wrapper.misses = misses
        wrapper.cache = cache
        return wrapper 
    return decorator
