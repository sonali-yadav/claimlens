from collections import defaultdict, deque
from datetime import date, timedelta

from .models import Claim


class ClaimHistory:
    def __init__(self, window_days: int = 30):
        self.window = timedelta(days=window_days)
        self.history = defaultdict(deque)
        

    def add(self, claim: Claim) -> None:
        """Add a claim to the holder's history, evicting old claims outside the window."""
        holder_claims = self.history[claim.holder_id]
        if holder_claims and claim.claim_date < holder_claims[-1].claim_date:
            raise ValueError("Claim date cannot be earlier than the holder's latest claim.")
        holder_claims.append(claim)
        self._evict(holder_claims, claim.claim_date)

    def count_recent(self, holder_id: str, as_of: date) -> int:
        """Claims where (as_of - claim_date) < window. Unknown holder -> 0"""
        holders_claims = self.history.get(holder_id)
        if not holders_claims:
            return 0
        self._evict(holders_claims, as_of)
        return len(holders_claims)

    def holders(self):
        return self.history.keys()

    def _evict(self, q, as_of: date) -> None:
        """popleft() while the oldest claim is window-or-more days before as_of."""
        if not q:
            return
        while q and (as_of - q[0].claim_date) >= self.window:
            q.popleft()
