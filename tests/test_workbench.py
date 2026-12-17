"""工作台 HTTP 层的并发与任务化回归测试。"""

from __future__ import annotations

import threading
import time

from fkgb.workbench import app


def _reset_demo_state(monkeypatch):
    monkeypatch.setattr(app, "_DEMO_JOBS", {})
    monkeypatch.setattr(app, "_DEMO_LAST_TOKEN", "")
    monkeypatch.setattr(app, "_DEMO_GEN",
                        {"state": "idle", "n": None, "started": None,
                         "finished": None, "error": None})
    # 只测调度，不真的生成 / 载入数据
    monkeypatch.setattr(app, "_demo_worker", lambda *args, **kwargs: None)


def test_start_demo_does_not_deadlock_during_loading(monkeypatch):
    """旧实现持 _DEMO_LOCK 再调 demo_progress()，第二次点击会永久卡死。"""
    _reset_demo_state(monkeypatch)
    app._DEMO_JOBS["t0"] = {
        "token": "t0", "state": "generating", "n": 30000, "message": "",
        "error": None, "started": time.time(), "finished": None,
        "session": None, "slots": None, "meta": {}, "demo_set": "bank30k"}
    app._DEMO_LAST_TOKEN = "t0"

    out = {}
    t = threading.Thread(target=lambda: out.update(job=app.start_demo(4000)),
                         daemon=True)
    t.start()
    t.join(2)
    assert not t.is_alive(), "start_demo 在生成窗口内卡死"
    assert out["job"]["state"] in ("queued", "generating", "loading", "ready")

    p = threading.Thread(target=app.demo_progress, daemon=True)
    p.start()
    p.join(1)
    assert not p.is_alive(), "demo_progress 被同一把锁堵死"


def test_demo_jobs_are_isolated_per_request(monkeypatch):
    _reset_demo_state(monkeypatch)
    a = app.start_demo(30000)
    b = app.start_demo(4000)
    assert a["token"] and b["token"] and a["token"] != b["token"]
    assert app.demo_progress(a["token"])["n"] == 30000
    assert app.demo_progress(b["token"])["n"] == 4000


def test_concurrent_demo_posts_all_return(monkeypatch):
    _reset_demo_state(monkeypatch)
    results = []
    lock = threading.Lock()

    def submit():
        t0 = time.time()
        job = app.start_demo(4000)
        with lock:
            results.append((time.time() - t0, job["token"]))

    threads = [threading.Thread(target=submit) for _ in range(10)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(2)
    assert len(results) == 10
    assert max(elapsed for elapsed, _ in results) < 1.0
    assert len({token for _, token in results}) == 10


def test_run_job_dedup_and_result():
    sess = app.Session()
    calls = []

    def work():
        calls.append(1)
        time.sleep(0.2)
        return {"rows": 3}

    first = app._job_start(sess, "run", ("run", "INS_CI", 2, 200, "all", None),
                           work, 5)
    second = app._job_start(sess, "run", ("run", "INS_CI", 2, 200, "all", None),
                            work, 5)
    assert first["id"] == second["id"]
    for _ in range(100):
        view = app.job_status(sess, first["id"])
        if view["state"] == "done":
            break
        time.sleep(0.02)
    assert view["state"] == "done"
    assert view["result"] == {"rows": 3}
    assert calls == [1], "同参数重复提交不应重复计算"
    assert view["expected_seconds"] == 5


def test_prepare_run_fits_only_once(monkeypatch):
    """回测预热与用户点打分走同一把锁、同一份缓存，只拟合一次。"""
    sess = app.Session()
    calls = []
    monkeypatch.setattr(app, "_cfg", lambda *a, **k: object())
    monkeypatch.setattr(app.engine, "load_bank_inputs", lambda *a, **k: object())
    monkeypatch.setattr(app.engine, "fit_model",
                        lambda *a, **k: calls.append("fit") or {})
    monkeypatch.setattr(app.engine, "score_candidates", lambda *a, **k: [])
    monkeypatch.setattr(app.engine, "covered_candidates", lambda *a, **k: [])
    monkeypatch.setattr(app.engine, "diagnostics",
                        lambda *a, **k: {"as_of": "2024-01"})
    monkeypatch.setattr(app.engine, "cohort_masks", lambda *a, **k: {})

    first = app._prepare_run(sess, "INS_CI", 2)
    second = app._prepare_run(sess, "INS_CI", 2)
    assert first is second
    assert calls == ["fit"]


def test_backtest_prewarms_scoring_cache(monkeypatch):
    sess = app.Session()
    monkeypatch.setattr(app, "_cfg", lambda *a, **k: object())
    monkeypatch.setattr(app, "_available_products", lambda *a, **k: [])
    monkeypatch.setattr(app.engine, "evaluate",
                        lambda *a, **k: {"arms": {}, "target_product": "INS_CI"})
    prepared = []
    monkeypatch.setattr(app, "_prepare_run",
                        lambda s, t, h: prepared.append((t, h)) or {})

    out = app.backtest_session(sess, "INS_CI", 2, null_controls=True)
    assert prepared == [("INS_CI", 2)]
    assert out["prewarm_ok"] is True
    assert out["prewarm_seconds"] >= 0
    assert out["max_hops"] == 2


def test_job_request_id_is_idempotent_after_done():
    """POST 响应丢失后的重试必须复用原 job，即使任务已经跑完。"""
    sess = app.Session()
    calls = []

    def work():
        calls.append(1)
        return {"ok": 1}

    key = ("run", "INS_CI", 2, 200, "all", None)
    first = app._job_start(sess, "run", key, work, 5, request_id="req-1")
    for _ in range(100):
        view = app.job_status(sess, first["id"])
        if view["state"] == "done":
            break
        time.sleep(0.02)
    assert view["state"] == "done"

    retry = app._job_start(sess, "run", key, work, 5, request_id="req-1")
    assert retry["id"] == first["id"], "同一 request_id 重试不能新建任务"
    assert calls == [1]

    again = app._job_start(sess, "run", key, work, 5, request_id="req-2")
    assert again["id"] != first["id"], "新的逻辑提交应创建新任务"


def test_purge_sessions_respects_ttl_cap_and_running_jobs(monkeypatch):
    now = time.time()
    sessions = {}
    monkeypatch.setattr(app, "_SESSIONS", sessions)

    fresh = app.Session()
    idle = app.Session()
    busy = app.Session()
    idle.last_seen = now - 10_000
    busy.last_seen = now - 10_000
    busy.jobs["j1"] = {"state": "running"}
    for s in (fresh, idle, busy):
        sessions[s.id] = s

    removed = app.purge_sessions(now=now, ttl=3_600, max_sessions=10)
    assert removed == [idle.id]
    assert fresh.id in sessions
    assert busy.id in sessions, "有运行中任务的会话不能被清理"

    more = [app.Session() for _ in range(4)]
    for i, s in enumerate(more):
        s.last_seen = now - 100 + i
        sessions[s.id] = s
    removed = app.purge_sessions(now=now, ttl=3_600, max_sessions=3)
    assert len(sessions) == 3
    assert busy.id in sessions, "清理到上限时仍要跳过运行中会话"
    assert len(removed) >= 1
