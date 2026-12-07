from agent_grid.placement import WorkerView, decide

NOW = 1_000_000.0


def w(name, backend, free=8000, busy=False, reason="", seen=NOW):
    return WorkerView(name, backend, free, busy, reason, seen)


def test_cuda_node_takes_job_when_idle():
    ok, why = decide(1500, w("pc", "cuda"), [w("mac", "mps")], NOW)
    assert ok and "preferred" in why


def test_mac_leaves_job_for_idle_cuda_node():
    ok, why = decide(1500, w("mac", "mps"), [w("pc", "cuda")], NOW)
    assert not ok and "left for pc" in why


def test_mac_falls_back_when_cuda_node_offline():
    ok, why = decide(1500, w("mac", "mps"), [w("pc", "cuda", seen=NOW - 3 * 3600)], NOW)
    assert ok and "fallback" in why and "offline" in why and "3.0h ago" in why


def test_mac_falls_back_when_cuda_node_busy():
    pc = w("pc", "cuda", busy=True, reason="steam using 6000 MB")
    ok, why = decide(1500, w("mac", "mps"), [pc], NOW)
    assert ok and "busy: steam using 6000 MB" in why


def test_mac_falls_back_when_cuda_node_short_of_memory():
    ok, why = decide(1500, w("mac", "mps"), [w("pc", "cuda", free=900)], NOW)
    assert ok and "short of memory" in why


def test_job_that_does_not_fit_is_refused_not_attempted():
    ok, why = decide(20000, w("pc", "cuda", free=11000), [], NOW)
    assert not ok and "needs 20000 MB" in why


def test_busy_node_never_claims():
    ok, _ = decide(100, w("pc", "cuda", busy=True), [], NOW)
    assert not ok


def test_lone_mac_is_best_registered():
    ok, why = decide(1500, w("mac", "mps"), [], NOW)
    assert ok and "best node registered" in why
