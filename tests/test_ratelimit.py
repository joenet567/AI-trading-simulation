from __future__ import annotations

from papertrade.data.ratelimit import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_never_more_than_max_calls_in_any_window():
    clock = FakeClock()
    limiter = RateLimiter(200, 60.0, clock=clock.time, sleep=clock.sleep)
    stamps = []
    for _ in range(650):
        limiter.acquire()
        stamps.append(clock.now)
        clock.now += 0.01
    for i, start in enumerate(stamps):
        in_window = sum(1 for t in stamps[i:] if t - start < 60.0)
        assert in_window <= 200
    assert clock.slept, "the limiter should have had to wait"
    assert limiter.total_calls == 650


def test_no_waiting_below_the_limit():
    clock = FakeClock()
    limiter = RateLimiter(5, 60.0, clock=clock.time, sleep=clock.sleep)
    for _ in range(5):
        limiter.acquire()
    assert clock.slept == []


def test_wrap_counts_every_call_and_passes_values_through():
    clock = FakeClock()
    limiter = RateLimiter(2, 10.0, clock=clock.time, sleep=clock.sleep)
    wrapped = limiter.wrap(lambda x, y=0: x + y)
    assert [wrapped(1), wrapped(2, y=3), wrapped(4)] == [1, 5, 4]
    assert limiter.total_calls == 3 and len(clock.slept) == 1 and 10.0 <= clock.slept[0] < 10.01
