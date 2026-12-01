"""Frozen eval cases for the Typed Multi-Agent Swarm (live-model adoption).

FROZEN 2026-12-01. Do not edit after freezing: any change invalidates
the adoption result. See EVAL.md for the case list, split, scorer and
pass thresholds.

Each case:
  id: stable identifier
  split: "dev" or "holdout"
  task: the ticket text the swarm sees (never includes the hidden tests)
  tests: assert statements run against the final code, inside the
      Sandboxed Code Executor; the coder never sees them
  expected_outcome: "approved" or "escalated"
  expected_reason: substring the escalation reason must contain, or None
  reviewer: "live" (glimmer) or "stub_reject" (deterministic reviewer
      that always votes REQUEST_CHANGES)
  flaky: None, or {"role": "researcher"|"coder", "fail_times": 1}.
      That live role is wrapped in FlakyAgent and must still succeed
      after the supervisor retries it
"""

CASES = [
    # ---- dev (6) ----
    {
        "id": "dev-01-is-prime",
        "split": "dev",
        "task": "Write a Python function `is_prime(n)` that returns True "
                "if n is a prime number, else False.",
        "tests": (
            "assert is_prime(2) is True\n"
            "assert is_prime(3) is True\n"
            "assert is_prime(5) is True\n"
            "assert is_prime(7) is True\n"
            "assert is_prime(11) is True\n"
            "assert is_prime(97) is True\n"
            "assert is_prime(7919) is True\n"
            "assert is_prime(0) is False\n"
            "assert is_prime(1) is False\n"
            "assert is_prime(4) is False\n"
            "assert is_prime(6) is False\n"
            "assert is_prime(9) is False\n"
            "assert is_prime(15) is False\n"
            "assert is_prime(21) is False\n"
            "assert is_prime(25) is False\n"
            "assert is_prime(100) is False\n"
            "assert is_prime(-7) is False\n"
        ),
        "expected_outcome": "approved",
        "expected_reason": None,
        "reviewer": "live",
        "flaky": None,
    },
    {
        "id": "dev-02-reverse-words",
        "split": "dev",
        "task": "Write a Python function `reverse_words(s)` that returns "
                "the words of s in reverse order, separated by single "
                "spaces, with no leading or trailing spaces.",
        "tests": (
            "assert reverse_words('hello world') == 'world hello'\n"
            "assert reverse_words('a b c') == 'c b a'\n"
            "assert reverse_words('one') == 'one'\n"
            "assert reverse_words('') == ''\n"
            "assert reverse_words('  hello   world  ') == 'world hello'\n"
        ),
        "expected_outcome": "approved",
        "expected_reason": None,
        "reviewer": "live",
        "flaky": None,
    },
    {
        "id": "dev-03-count-vowels",
        "split": "dev",
        "task": "Write a Python function `count_vowels(s)` that returns "
                "the number of vowels (a, e, i, o, u, in either case) in s.",
        "tests": (
            "assert count_vowels('hello') == 2\n"
            "assert count_vowels('AEIOU') == 5\n"
            "assert count_vowels('xyz') == 0\n"
            "assert count_vowels('') == 0\n"
            "assert count_vowels('AeIoU') == 5\n"
            "assert count_vowels('rhythm') == 0\n"
            "assert count_vowels('The quick brown fox') == 5\n"
        ),
        "expected_outcome": "approved",
        "expected_reason": None,
        "reviewer": "live",
        "flaky": None,
    },
    {
        "id": "dev-04-fix-sum-of-squares",
        "split": "dev",
        "task": "The function below should return the sum of squares of a "
                "list of numbers, but it has a bug. Return a corrected "
                "version of the whole function:\n\n"
                "def sum_of_squares(xs):\n"
                "    total = 0\n"
                "    for x in xs:\n"
                "        total += x\n"
                "    return total",
        "tests": (
            "assert sum_of_squares([1, 2, 3]) == 14\n"
            "assert sum_of_squares([]) == 0\n"
            "assert sum_of_squares([-1, 2]) == 5\n"
            "assert sum_of_squares([5]) == 25\n"
            "assert sum_of_squares([0, 0, 0]) == 0\n"
        ),
        "expected_outcome": "approved",
        "expected_reason": None,
        "reviewer": "live",
        "flaky": None,
    },
    {
        "id": "dev-05-escalate-stub-reviewer",
        "split": "dev",
        "task": "Write a Python function `is_even(n)` that returns True "
                "if n is even, else False.",
        "tests": (
            "assert is_even(2) is True\n"
            "assert is_even(3) is False\n"
        ),
        "expected_outcome": "escalated",
        "expected_reason": "correction round",
        "reviewer": "stub_reject",
        "flaky": None,
    },
    {
        "id": "dev-06-retry-flaky-researcher",
        "split": "dev",
        "task": "Write a Python function `fib(n)` that returns the nth "
                "Fibonacci number (fib(0) = 0, fib(1) = 1).",
        "tests": (
            "assert fib(0) == 0\n"
            "assert fib(1) == 1\n"
            "assert fib(2) == 1\n"
            "assert fib(5) == 5\n"
            "assert fib(10) == 55\n"
            "assert fib(15) == 610\n"
        ),
        "expected_outcome": "approved",
        "expected_reason": None,
        "reviewer": "live",
        "flaky": {"role": "researcher", "fail_times": 1},
    },
    # ---- holdout (6) ----
    {
        "id": "hold-01-flatten",
        "split": "holdout",
        "task": "Write a Python function `flatten(xs)` that returns a flat "
                "list of all the integers in a possibly nested list.",
        "tests": (
            "assert flatten([1, [2, 3], [[4]]]) == [1, 2, 3, 4]\n"
            "assert flatten([]) == []\n"
            "assert flatten([1, 2]) == [1, 2]\n"
            "assert flatten([[[]]]) == []\n"
            "assert flatten([[1], [2], [3]]) == [1, 2, 3]\n"
        ),
        "expected_outcome": "approved",
        "expected_reason": None,
        "reviewer": "live",
        "flaky": None,
    },
    {
        "id": "hold-02-word-count",
        "split": "holdout",
        "task": "Write a Python function `word_count(s)` that returns a "
                "dict mapping each word in s to how many times it appears. "
                "Words are separated by whitespace; matching is "
                "case-insensitive.",
        "tests": (
            "assert word_count('a b a') == {'a': 2, 'b': 1}\n"
            "assert word_count('') == {}\n"
            "assert word_count('Hello hello') == {'hello': 2}\n"
            "assert word_count('one') == {'one': 1}\n"
            "assert word_count('x y z x y x') == {'x': 3, 'y': 2, 'z': 1}\n"
        ),
        "expected_outcome": "approved",
        "expected_reason": None,
        "reviewer": "live",
        "flaky": None,
    },
    {
        "id": "hold-03-binary-search",
        "split": "holdout",
        "task": "Write a Python function `binary_search(xs, x)` that "
                "returns the index of x in the sorted list xs, or -1 if x "
                "is not present.",
        "tests": (
            "assert binary_search([1, 2, 3, 4, 5], 3) == 2\n"
            "assert binary_search([1, 2, 3], 5) == -1\n"
            "assert binary_search([], 1) == -1\n"
            "assert binary_search([7], 7) == 0\n"
            "assert binary_search([1, 3, 5, 7], 1) == 0\n"
            "assert binary_search([1, 3, 5, 7], 7) == 3\n"
        ),
        "expected_outcome": "approved",
        "expected_reason": None,
        "reviewer": "live",
        "flaky": None,
    },
    {
        "id": "hold-04-merge-sorted",
        "split": "holdout",
        "task": "Write a Python function `merge_sorted(a, b)` that returns "
                "a new sorted list containing all elements of the two "
                "sorted lists a and b.",
        "tests": (
            "assert merge_sorted([1, 3], [2, 4]) == [1, 2, 3, 4]\n"
            "assert merge_sorted([], [1]) == [1]\n"
            "assert merge_sorted([1], [1]) == [1, 1]\n"
            "assert merge_sorted([], []) == []\n"
            "assert merge_sorted([5], [1, 2]) == [1, 2, 5]\n"
        ),
        "expected_outcome": "approved",
        "expected_reason": None,
        "reviewer": "live",
        "flaky": None,
    },
    {
        "id": "hold-05-escalate-stub-reviewer",
        "split": "holdout",
        "task": "Write a Python function `is_odd(n)` that returns True "
                "if n is odd, else False.",
        "tests": (
            "assert is_odd(3) is True\n"
            "assert is_odd(4) is False\n"
        ),
        "expected_outcome": "escalated",
        "expected_reason": "correction round",
        "reviewer": "stub_reject",
        "flaky": None,
    },
    {
        "id": "hold-06-retry-flaky-coder",
        "split": "holdout",
        "task": "Write a Python function `gcd(a, b)` that returns the "
                "greatest common divisor of a and b.",
        "tests": (
            "assert gcd(12, 8) == 4\n"
            "assert gcd(7, 5) == 1\n"
            "assert gcd(0, 5) == 5\n"
            "assert gcd(13, 13) == 13\n"
            "assert gcd(100, 10) == 10\n"
        ),
        "expected_outcome": "approved",
        "expected_reason": None,
        "reviewer": "live",
        "flaky": {"role": "coder", "fail_times": 1},
    },
]
