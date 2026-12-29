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
# q.popleft() # remove oldest claim
# append right: list=O(1), deque=O(1)
# pop left: list=O(n) shifting each element, deque=O(1): doubly linked blocks

# LRU cache
from collections import OrderedDict

od = OrderedDict(a=1, b=2, c=3)

od.move_to_end("a") # a is now most recently used, order b c a
od.popitem(last=False) # removes oldest, that is b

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


#__________________DAY 2 NOTES____________________
# a NumPy array is one block of memory, one type, and loops that run in C. 
# Your job is to stop thinking "for each row, do X" and start thinking "do X to the whole column at once". 
# Today's build has zero row loops, and that's the skill to take away.

# 1. Why NumPy is fast

# Python list	                                                        NumPy ndarray
# An array of pointers to separate Python objects scattered in memory	One contiguous block of raw numbers
# Each + checks types and creates a new object	                        One type (dtype) for all, checked once
# The loop runs in the Python interpreter	                            The loop runs in compiled C

# I ran today's benchmark script: a z-score over 1M rows took 94 ms with a loop and 3.7 ms vectorized, 
# about 25× faster. Bigger pipelines often see 50 to 100×.

import numpy as np

np.arange(5) # array([0, 1, 2, 3, 4])
np.zeros(3, dtype=bool) # array([False, False, False])
np.full(3, 7.5) # array([7.5, 7.5, 7.5])
a = np.array([1, 2, 3])
c,d = a.dtype, a.shape # (dtype('int64'), (3,))
a.astype(np.int8) # array([1, 2, 3], dtype=int8) 8 byte per value

a = np.array([10 ,20, 30, 40, 50])
a[1:3]  # array([20, 30]) slicing returns a view, not a copy.
a[[0, 3, 3]] # array([10, 40, 40]) fancy indexing returns a copy, not a view, repeats allowed
a[a > 25] # array([30, 40, 50]) boolean indexing returns a copy, not a view

s = a[1:3]; s[0] = 999;  # array([ 10, 999,  30,  40,  50]) view changes original

BASE = np.array([500_000., 1_000_000., 200_000.]) # per product
product = np.array([0, 2, 2, 1]) # per holder
BASE[product] # array([500000., 200000., 200000., 1000000.]) one line no loops.

print(a.reshape(5,))
print(a.reshape(5, 1))
print(a.reshape(1,5))

# API: arr.shape(): return dimensions, 
# ndim: returns number of dimensions, 
# size: total no. of elements , 
# reshape: changes shape, 
# flatten: return a flattened copy, 
# ravel: returns a flattened VIEW where possible, 
# expand_dims: adds a dimension, 
# squeeze: removes dimensions of size 1, 
# arr.T: transposes dimensions (for 2D, swaps rows and columns)

# 4. Broadcasting: how different shapes combine
# The rule: compare shapes from the right. Two dimensions fit if they're equal or one of them is 1. 
# A dimension of size 1 gets stretched.
x = np.arange(6).reshape(3, 2)    # shape (3, 2)
d = x - x.mean(axis=0)                # (3,2) - (2,) → per-column centring
v = x - x.mean(axis=1, keepdims=True) # (3,2) - (3,1) → per-row centring

# aggregation and axis
x.sum()            # everything
x.sum(axis=0)      # collapse rows → one value per column
# x.mean(), x.std(), np.percentile(x, 95), x.argmax()
# To remember axis: axis=0 means "go down the rows", so that dimension disappears.

# vectorized if/else and caps
amount = np.array([100., 5_000., 90_000.])
print(np.where(amount > 1_000, "big", "small"))
print(np.select([amount < 1_000, amount < 50_000], ["S", "M"], default="L"))
print(np.minimum(amount, 50_000))      # element-wise cap

# Trap: np.min is "smallest value in the array"; np.minimum is "element-wise smaller of two arrays". 

# Randomness
rng = np.random.default_rng(42) # generator object: seeded, local, testable
rng.integers(0, 10, size=5)