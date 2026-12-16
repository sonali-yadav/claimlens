#__________________DAY 1 NOTES____________________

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
# slots=True saves memory by not creating __dict__ for each instance. 
# It also makes the class faster to create and access attributes.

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


from collections import deque # deque can be used as a sliding window as well

q = deque(maxlen=3) # count based window, eg last 3 claims
for x in range(5): q.append(x)
print(q) # deque([2, 3, 4], maxlen=3), oldest numbers dropped off from left end

q = deque() # time based window, eg claims in last 30 days.
q.popleft() # remove oldest claim
# append right: list=O(1), deque=O(1)
# pop left: list=O(n) shifting each element, deque=O(1): doubly linked blocks

# LRU cache
from collections import OrderedDict

od = OrderedDict(a=1, b=2, c=3)

od.move_to_end("a") # a is now most recently used, order b c a
od.pop_item(last=False) # removes oldest, that is b

# a decorator that takes args has 3 layers
from functools import wraps

def repeat(times):  # 1. factory: receives argument
    def decorator(func):  # 2. decorator: receives the function
        @wraps(func)  # keeps __name__ and __doc__ of the function
        def wrapper(*args, **kwargs):  # 3. wrapper: runs on every call
            for _ in range(times):
                result = func(*args, **kwargs)
            return result
        wrapper.calls = 0  # functions are objects; state can be attached to them
        return wrapper
    return decorator

# LRU = OrderedDict for the order + move_to_end on a hit + popitem(last=False) when over capacity. 
# Python 3.9 has functools.cache with maxsize param, which is a decorator that implements LRU cache.

gen = (x for x in [1, 2, 3])
sum(gen) # 6, generator is consumed
sum(gen) # 0, generator is exhausted, with no error. 
# Generators are iterators, and iterators are exhausted after one pass. 
# Use itertools.tee to create multiple independent iterators from a single iterable.

# The pattern to remember: x in some_method() hides cost. 
# A membership test is only O(1) when you test against the dict or set itself. 
# If you call a method that builds a collection, you pay O(n) before the check even starts. 
# Interviewers love asking about this.

# 1. popleft vs pop(0): 4/5
# deque.popleft() is O(1) due to the internal implementation being a doubly linked list. 
# list.pop(0) on the other hand will shift each element one place leftside hence O(n).
# That's correct. To make it complete: CPython's deque is a doubly linked list of fixed-size blocks 
# (64 slots each), not of single items. That's why it's O(1) at both ends but O(n) 
# for d[i] in the middle, while list[i] is O(1). So the trade-off is 
# fast ends (deque) vs fast random access (list).

# 2a. Counter: 3/5
# Correct, but it stops at "what". The 30-second version:
# Counter is a dict subclass mapping items to counts. A missing key returns 0 without inserting it, 
# unlike defaultdict. most_common(k) uses a heap, so top-k is O(n log k). 
# Counters support +, -, &, |, and update() adds counts instead of replacing them. 
# I used it for top claimants per holder. The gotcha: subtraction drops zero and negative counts.

# 2b. Decorators: 2.5/5
# Two issues an interviewer would catch:
# "A decorator is a design pattern." Not quite. 
# Python's @deco is syntax for func = deco(func): a function that takes a callable and returns a callable. 
# It works because functions are first-class objects and closures keep state. 
# It's related to the GoF Decorator pattern, but it isn't the same thing.
# The layers: you said 3 but described 2. Here are all three:
# Layer	                Receives	                    Returns
# Factory lru(maxsize)	the decorator's arguments	    the decorator
# Decorator	            the function	                the wrapper
# Wrapper	            each call's *args, **kwargs	    the result

# Missing gotcha: @wraps(func). Without it, the decorated function loses its __name__ and docstring, 
# which breaks logging, debugging and tools like pytest.

# 2c. LRU cache: 3.5/5
# An lru cache is a simple cache that keeps the n most recently used entries and in case the max size 
# is reached, it evicts the least recently accessed entry.
# Correct. Add the how: "a hash map plus a doubly linked list gives O(1) get and put. 
# The map finds the node, and the list keeps recency order. OrderedDict is exactly that pair, 
# which is why it fit." Also say that "used" means both reads and writes update recency, 
# and that functools.lru_cache already exists (its arguments must be hashable). 
# This is LeetCode 146, a very common interview question, so practise the hash map + linked list version too.