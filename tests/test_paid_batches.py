import time

import pytest

import laceleaf


def test_item_retry(b):
    items = b.add_table("items", [{"i": i} for i in range(203)], key="i")
    calls = []

    @laceleaf.tool(columns={"value": int}, paid=True, version="test")
    def post(batch):
        calls.append([r["i"] for r in batch])
        return [r.failure("temporary") if r["i"] == 50 and len(calls) == 1 else r.result(value=r["i"])
                for r in batch]

    first = items.order("i").run(post, into="out", batch=100)
    assert first.summary.failed == 1 and first.count() == 202
    assert list(map(len, calls)) == [100, 100, 3]
    second = items.run(post, into="out", batch=100)
    assert second.summary.reused == 202 and second.count() == 203
    assert calls[3:] == [[50]]


@pytest.mark.parametrize("paid,override", [(True, False), (False, False)])
def test_no_split(b, paid, override):
    items = b.add_table("items", [{"i": i} for i in range(6)])
    sizes = []

    @laceleaf.tool(columns={"value": int}, paid=paid)
    def broken(batch):
        sizes.append(len(batch))
        raise RuntimeError("service down")

    with pytest.warns(UserWarning, match="All 6"):
        result = items.run(broken, batch=6, split_on_error=override)
    assert result.summary.failed == 6
    assert sizes == [6]


def test_rate(b):
    items = b.add_table("items", [{"i": i} for i in range(5)])
    starts = []

    @laceleaf.tool(columns={"value": int})
    def request(row):
        starts.append(time.monotonic())
        return row.result(value=row["i"])

    items.run(request, parallel=4, rate_limit=20)
    assert len(starts) == 5 and starts[-1] - starts[0] >= .18
    for rate in (0, -1, float("inf"), float("nan"), True):
        with pytest.raises(laceleaf.LaceleafError, match="rate_limit"):
            items.run(request, rate_limit=rate)


@pytest.mark.parametrize("error", [TimeoutError, ConnectionError])
@pytest.mark.parametrize("override", [None, True])
def test_transport_errors(b, error, override, monkeypatch):
    monkeypatch.setattr("laceleaf.pipeline.engine._wait_for_retry", lambda *args: False)
    items = b.add_table("items", [{"i": i} for i in range(2)])
    calls = []

    @laceleaf.tool(columns={"value": int})
    def flaky(batch):
        calls.append(len(batch))
        raise error("offline")

    with pytest.warns(UserWarning, match="All 2"):
        items.run(flaky, batch=2, split_on_error=override)
    assert calls == ([2] * 3 + [1] * 2 if override else [2] * 3)


def test_strict_keeps_successful_siblings(b):
    items = b.add_table("items", [{"i": i} for i in range(6)], key="i")

    @laceleaf.tool(columns={"value": int})
    def partial(batch):
        return [r.failure("bad address") if r["i"] == 1 else r.result(value=r["i"]) for r in batch]

    with pytest.raises(laceleaf.LaceleafError, match="bad address"):
        items.order("i").run(partial, into="out", batch=4, strict=True)
    assert sorted(row["value"] for row in b["out"].rows()) == [0, 2, 3]


@pytest.mark.parametrize("into", [None, "out"])
def test_stop_reason(b, into):
    items = b.add_table("items", [{"i": 1}])

    @laceleaf.tool(columns={"value": int})
    def halt(unit):
        raise laceleaf.Stop("missing key")

    summary = items.run(halt, into=into).summary
    assert summary.stopped and summary.stop_reason == "missing key"


def test_preview_counts_beyond_retained_failures(b, monkeypatch):
    monkeypatch.setattr("laceleaf.pipeline.calls._MAX_FAILURES", 2)
    items = b.add_table("items", [{"i": i} for i in range(4)])

    @laceleaf.tool(columns={"value": int})
    def broken(row):
        raise ValueError("bad input")

    with pytest.warns(UserWarning, match="All 4"):
        result = items.run(broken)
    assert len(result.failures) == 2 and result.summary.failed == 4


def test_transport_backoff_can_be_interrupted_and_is_bounded(monkeypatch):
    from laceleaf.pipeline.engine import _attempt_call, _wait_for_retry

    class Cancelled:
        def is_set(self):
            return False

        def wait(self, delay):
            waits.append(delay)
            return True

    def call(units):
        raise TimeoutError()

    waits = []
    event = Cancelled()
    assert _attempt_call(call, [], None, event) is None
    assert len(waits) == 1 and 1 <= waits[0] <= 2
    err = ConnectionError()
    err.retry_after = 10000
    assert _wait_for_retry(event, err, 0) and waits[-1] == 10000
    for bad in ("inf", "-inf", "nan", float("inf"), float("nan"), -5, "bad", True, 1e20):
        err.retry_after = bad
        assert _wait_for_retry(event, err, 0) and 1 <= waits[-1] <= 2
    assert _wait_for_retry(event, ConnectionError(), 10) and waits[-1] == 60


@pytest.mark.parametrize("into", ["out", None])
def test_outage_stops_after_two_exhausted_calls(b, monkeypatch, into):
    import socket

    monkeypatch.setattr("laceleaf.pipeline.engine._wait_for_retry", lambda *args: False)
    items = b.add_table("items", [{"i": i} for i in range(1000)])
    calls = []
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        endpoint = unused.getsockname()

        @laceleaf.tool(columns={"value": int})
        def unreachable(row):
            calls.append(row["i"])
            socket.create_connection(endpoint, timeout=1)

        with pytest.warns(UserWarning, match="All 2.*Provider unreachable"):
            result = items.order("i").run(unreachable, into=into)

    assert calls == [0, 0, 0, 1, 1, 1]
    assert result.summary.stopped and "Provider unreachable" in result.summary.stop_reason
    assert result.summary.failed == result.summary.processed == 2


def test_response_resets_outage_count(b, monkeypatch):
    monkeypatch.setattr("laceleaf.pipeline.engine._wait_for_retry", lambda *args: False)
    items = b.add_table("items", [{"i": i} for i in range(4)])

    @laceleaf.tool(columns={"value": int})
    def unreliable(batch):
        if batch[0]["i"] % 2 == 0:
            raise TimeoutError()
        return [row.result(value=row["i"]) for row in batch]

    result = items.order("i").run(unreliable, batch=1)
    assert not result.summary.stopped
    assert result.summary.failed == 2 and result.summary.processed == 4


def test_prior_failures_do_not_block_untried_rows(b, monkeypatch):
    monkeypatch.setattr("laceleaf.pipeline.engine._wait_for_retry", lambda *args: False)
    items = b.add_table("items", [{"i": i} for i in range(20)], key="i").order("i")

    @laceleaf.tool(columns={"value": int}, version="test")
    def fetch(row):
        if row["i"] in (3, 4):
            raise ConnectionError("site offline")
        return row.result(value=row["i"])

    first = items.run(fetch, into="out")
    assert first.summary.stopped
    second = items.run(fetch, into="out")
    assert not second.summary.stopped, second.summary.to_dict()
    assert second.summary.failed == 2 and second.count() == 18
