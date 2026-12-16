from collections import Counter, defaultdict
from typing import Iterable

from .models import Claim, ProductLine


class ClaimStats:
    def __init__(self, claims: Iterable[Claim]):
        self.per_holder = Counter()
        self.by_product = defaultdict(list)
        for claim in claims:
            self.per_holder[claim.holder_id] += 1
            self.by_product[claim.product].append(claim)
        self.by_product = dict(self.by_product)  # converting to regular dict for immutability

    def top_claimants(self, n: int) -> list[tuple[str, int]]:
        return self.per_holder.most_common(n)

    def total_by_product(self) -> dict[ProductLine, float]:
        return {product_line: sum(claim.amount for claim in claims) 
                for product_line, claims in self.by_product.items()}
