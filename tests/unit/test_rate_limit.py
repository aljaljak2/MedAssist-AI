from app.api.rate_limit import SlidingWindowLimiter


def test_sliding_window_allows_up_to_limit_then_recovers() -> None:
    now = [0.0]
    limiter = SlidingWindowLimiter(limit=2, window_s=60, clock=lambda: now[0])
    for _ in range(2):
        assert limiter.allowed("ip")
        limiter.record("ip")
    assert not limiter.allowed("ip")
    assert limiter.allowed("other-ip")
    assert limiter.retry_after_s("ip") == 60

    now[0] = 30
    assert not limiter.allowed("ip")
    now[0] = 60.5
    assert limiter.allowed("ip")
