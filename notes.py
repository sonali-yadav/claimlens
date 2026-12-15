from dataclasses import dataclass, replace, FrozenInstanceError

@dataclass(frozen=True, slots=True)
class Money:
    amount: float
    currency: str = "INR"

    def __post_init__(self):
        if self.amount < 0:
            raise ValueError("Negative money!")


m = Money(100)
# m.amount = 5 # FrozenInstanceError
m2 = replace(m, amount=200) # m2 is a new object, m unchanged
set_of_moneys = {m, Money(100)} # only 1 element will be there
print(set_of_moneys) # frozen + eq gives __hash__

# A Value Object is defined by its values, not its identity. Two claims with the same fields are equal.

from datetime import date

class Claim:
    @classmethod # alternate constructor
    def file(cls, policy, claim_id, claim_date, amount):
        return cls(claim_id, policy.policy_id, claim_date, amount)


from enum import StrEnum

class ProductLine(StrEnum):
    HEALTH = "health"
    MOTOR = "motor"


ProductLine("motor") is ProductLine.MOTOR # true
f"{ProductLine.HEALTH}" # "health"
ProductLine.MOTOR == "motor" # true


from collections import Counter

c = Counter(["H1", "H2", "H1", "H3", "H1"])
c.most_common(2) # [('H1', 3), ('H2', 1)]
c["Nobody"] # 0, no KeyError, no new key created
d = c + Counter(H2=5) # counters add, subtract, intersect
print(d) # Counter({'H2': 6, 'H1': 3, 'H3': 1})
print(Counter(list("strawberry")))


from collections import defaultdict

groups = defaultdict(list)
for holder, amount in [("H1", 10), ("H2", 5), ("H1", 7)]:
    groups[holder].append(amount) # creates [] on first touch

groups["ghost"] # creates "ghost": [] as a side effect
groups.get("ghost") # None, no side effect, read only lookup


from collections import deque

q = deque(maxlen=3) # count based window, eg last 3 claims
for x in range(5): q.append(x)
print(q) # deque([2, 3, 4], maxlen=3)

q = deque() # time based window, eg claims in last 30 days.
q.popleft() # remove oldest claim
# append right: list=O(1), deque=O(1)
# pop left: list=O(n), deque=O(1): doubly linked blocks

