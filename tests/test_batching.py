"""Scheduler unit tests (no GPU). Run: python -m pytest tests/ -q   or   python tests/test_batching.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paraqa.batching import Item, Policy, padding_fraction, select  # noqa: E402

MS = 1_000_000


def items(*specs):
    return [Item(req_id=f"r{i}", prompt_tokens=tokens, ready_ns=ready * MS)
            for i, (tokens, ready) in enumerate(specs)]


def ids(decision):
    return [item.req_id for item in decision.batch]


def test_fifo_takes_ready_order_and_respects_cap():
    pool = items((900, 0), (300, 1), (880, 2), (310, 3))
    d = select(Policy(kind="fifo", max_batch=2), pool, now_ns=5 * MS)
    assert ids(d) == ["r0", "r1"] and d.reason == "full"


def test_fifo_does_not_skip_a_request_that_does_not_fit():
    # 900 tokens fits alone (1028 <= 1100) but not beside another request (2 * 1028 > 1100);
    # r0 and r2 would fit together (2 * 428), yet FIFO must not pull r2 past r1.
    pool = items((300, 0), (900, 1), (300, 2))
    d = select(Policy(kind="fifo", max_batch=8, token_budget=1100, max_new_tokens=128, timeout_ms=50),
               pool, now_ns=2 * MS)
    assert ids(d) == ["r0"] and d.reason == "full"      # r1 blocks; r2 is not pulled past it


def test_token_budget_exact_fit_and_one_over():
    policy = Policy(kind="fifo", max_batch=8, token_budget=2 * (400 + 128), max_new_tokens=128)
    assert ids(select(policy, items((400, 0), (400, 1)), 0)) == ["r0", "r1"]
    assert ids(select(policy, items((400, 0), (401, 1)), 0)) == ["r0"]


def test_request_that_cannot_fit_alone_is_rejected_not_queued_forever():
    policy = Policy(kind="fifo", token_budget=1000, max_new_tokens=128)
    d = select(policy, items((2000, 0), (100, 1)), 0)
    assert d.batch is None and [i.req_id for i in d.reject] == ["r0"]


def test_timer_holds_partial_batch_then_releases_it():
    policy = Policy(kind="fifo", max_batch=4, timeout_ms=20)
    pool = items((500, 0), (500, 5))
    waiting = select(policy, pool, now_ns=10 * MS)
    assert waiting.batch is None and waiting.wake_ns == 20 * MS
    assert ids(select(policy, pool, now_ns=20 * MS)) == ["r0", "r1"]
    assert ids(select(policy, pool, now_ns=10 * MS, draining=True)) == ["r0", "r1"]


def test_zero_timer_is_work_conserving():
    assert ids(select(Policy(kind="fifo", max_batch=4, timeout_ms=0), items((500, 0)), 0)) == ["r0"]


def test_length_policy_groups_the_fullest_bucket():
    pool = items((900, 0), (300, 1), (880, 2), (310, 3), (320, 4))
    d = select(Policy(kind="length", max_batch=4, aging_ms=50, timeout_ms=0), pool, now_ns=5 * MS)
    assert ids(d) == ["r1", "r3", "r4"]                 # three requests in the 257..512 bucket


def test_length_policy_tie_goes_to_bucket_with_oldest_request():
    pool = items((900, 0), (300, 1), (880, 2), (310, 3))
    d = select(Policy(kind="length", max_batch=4, aging_ms=50, timeout_ms=0), pool, now_ns=5 * MS)
    assert ids(d) == ["r0", "r2"]


def test_aging_prevents_starvation_of_a_lone_long_request():
    pool = items((1900, 0), (300, 40), (310, 41), (320, 42))
    policy = Policy(kind="length", max_batch=4, aging_ms=50, timeout_ms=0)
    assert ids(select(policy, pool, now_ns=45 * MS)) == ["r1", "r2", "r3"]
    aged = select(policy, pool, now_ns=50 * MS)
    assert ids(aged) == ["r0"] and aged.reason == "aged"


def test_length_policy_waits_for_same_bucket_arrivals_until_timer():
    policy = Policy(kind="length", max_batch=4, aging_ms=50, timeout_ms=20)
    pool = items((300, 0))
    d = select(policy, pool, now_ns=5 * MS)
    assert d.batch is None and d.wake_ns == 20 * MS
    assert ids(select(policy, pool, now_ns=20 * MS)) == ["r0"]


def test_empty_pool_and_padding_fraction():
    assert select(Policy(), [], 0).batch is None
    assert padding_fraction([100, 100]) == 0.0
    assert abs(padding_fraction([100, 300]) - (1 - 400 / 600)) < 1e-12


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
