"""Static batch construction: FIFO and length-aware selection with a shared memory admission rule.

Pure Python and clock-free (the caller passes `now_ns`), so the policies can be unit-tested and
replayed in simulation with exactly the logic used on the GPU path.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Item:
    req_id: str
    prompt_tokens: int
    ready_ns: int
    payload: dict = field(default_factory=dict, compare=False)


@dataclass
class Policy:
    kind: str = "fifo"                       # "fifo" | "length"
    max_batch: int = 8
    token_budget: int | None = None          # K in  B * (L_max + G) <= K
    max_new_tokens: int = 128
    timeout_ms: float = 0.0                  # batch-formation timer, from the oldest candidate
    aging_ms: float = 50.0                   # length policy: older requests take priority
    buckets: tuple[int, ...] = (256, 512, 1024, 2048)

    def fits(self, size: int, longest: int) -> bool:
        if size > self.max_batch:
            return False
        return self.token_budget is None or size * (longest + self.max_new_tokens) <= self.token_budget

    def bucket(self, prompt_tokens: int) -> int:
        for index, bound in enumerate(self.buckets):
            if prompt_tokens <= bound:
                return index
        return len(self.buckets)


@dataclass
class Decision:
    batch: list[Item] | None = None          # dispatch now
    reject: list[Item] = field(default_factory=list)   # cannot fit even alone
    wake_ns: int | None = None               # otherwise re-evaluate no later than this time
    reason: str = ""


def _extend(policy: Policy, anchor: Item, candidates: list[Item]) -> tuple[list[Item], bool]:
    """Append candidates in order while the admission rule holds. Returns (batch, blocked):
    blocked is True when a candidate existed but did not fit (the batch is capacity-limited)."""
    batch, longest = [anchor], anchor.prompt_tokens
    for item in candidates:
        if len(batch) == policy.max_batch:
            return batch, True
        if not policy.fits(len(batch) + 1, max(longest, item.prompt_tokens)):
            return batch, True               # FIFO never skips; the length policy stops as well
        batch.append(item)
        longest = max(longest, item.prompt_tokens)
    return batch, len(batch) == policy.max_batch


def select(policy: Policy, pool: list[Item], now_ns: int, draining: bool = False) -> Decision:
    """Choose the next batch from `pool` (kept in ready order, oldest first)."""
    reject = [item for item in pool if not policy.fits(1, item.prompt_tokens)]
    if reject:
        return Decision(reject=reject, reason="does_not_fit_alone")
    if not pool:
        return Decision(reason="empty")
    timeout_ns = int(policy.timeout_ms * 1e6)

    if policy.kind == "fifo":
        batch, full = _extend(policy, pool[0], pool[1:])
        if full or draining or now_ns - batch[0].ready_ns >= timeout_ns:
            return Decision(batch=batch, reason="full" if full else "drain" if draining else "timer")
        return Decision(wake_ns=batch[0].ready_ns + timeout_ns, reason="collecting")

    if policy.kind != "length":
        raise ValueError(f"unknown policy {policy.kind}")
    aging_ns = int(policy.aging_ms * 1e6)
    oldest = pool[0]
    if now_ns - oldest.ready_ns >= aging_ns:
        anchor, aged = oldest, True
    else:
        groups: dict[int, list[Item]] = {}
        for item in pool:
            groups.setdefault(policy.bucket(item.prompt_tokens), []).append(item)
        # Most ready requests first; ties go to the bucket holding the oldest request.
        best = min(groups.values(), key=lambda g: (-len(g), g[0].ready_ns))
        anchor, aged = best[0], False
    mates = [item for item in pool if item is not anchor
             and policy.bucket(item.prompt_tokens) == policy.bucket(anchor.prompt_tokens)]
    batch, full = _extend(policy, anchor, mates)
    if full or aged or draining or now_ns - batch[0].ready_ns >= timeout_ns:
        return Decision(batch=batch, reason="full" if full else "aged" if aged
                        else "drain" if draining else "timer")
    return Decision(wake_ns=min(batch[0].ready_ns + timeout_ns, oldest.ready_ns + aging_ns),
                    reason="collecting")


def padding_fraction(lengths: list[int]) -> float:
    return 1.0 - sum(lengths) / (len(lengths) * max(lengths))
