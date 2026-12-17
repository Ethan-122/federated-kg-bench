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
