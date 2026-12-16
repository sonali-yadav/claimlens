# ClaimLens - Day 1 starter

    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install pytest
    pytest -q            # 24 tests, all red at the start

Suggested order (easiest first): models.py -> stats.py -> history.py -> utils/cache.py
Run one file at a time: pytest -q tests/test_models.py
