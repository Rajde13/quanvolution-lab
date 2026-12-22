"""The HTTP API: simulations, job streaming, limits and CORS."""

import json
import threading
import time

import pytest
import torch
from synthetic import synthetic

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from quanvlab import sim_torch as st
from quanvlab.api.app import Settings, create_app
from quanvlab.api.jobs import JobManager
from quanvlab.api.limits import RateLimiter
from quanvlab.circuits import random_spec
from quanvlab.data import Splits

ORIGIN = "https://rajde13.github.io"
PATCH = [0.1, 0.4, 0.8, 1.0]
SPEC = random_spec(7, depth=2, entangler="ring")
TRAIN = {"train_size": 500, "epochs": 2, "frontend": "raw", "head": "linear"}


def load_synthetic(dataset, seed, train_size):
    return Splits(synthetic(train_size, seed), synthetic(200, 1), synthetic(200, 2))


def make_client(settings=None, **jobs):
    jobs = {"load_splits": load_synthetic, **jobs}
    return TestClient(create_app(settings or Settings(), JobManager(**jobs)))


@pytest.fixture
def client():
    with make_client() as c:
        yield c


def events(client, job_id, **headers):
    """Read a job's whole stream as ``[(id, event, data)]``."""
    with client.stream("GET", f"/jobs/{job_id}/events", headers=headers) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        blocks = "".join(r.iter_text()).strip().split("\n\n")
    out = []
    for b in blocks:
        f = dict(line.split(": ", 1) for line in b.splitlines() if not line.startswith(":"))
        if f:
            out.append((int(f["id"]), f["event"], json.loads(f["data"])))
    return out


def simulate(client, **kw):
    return client.post("/simulate", json={"spec": SPEC.to_dict(), "patch": PATCH, **kw})


# ---- health and simulate ------------------------------------------------------------------------------------


def test_health_reports_versions_queue_and_limits(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["pennylane"]
    assert body["jobs"] == {"running": False, "queued": 0, "max_queue": 5}
    assert body["limits"]["train_size"] == [500, 5000]


@pytest.mark.parametrize("noise", [{}, {"depolarizing": 0.03, "readout": 0.02}])
def test_simulate_agrees_with_our_simulator(client, noise):
    body = simulate(client, **noise).json()
    x = torch.tensor([PATCH], dtype=torch.float64)
    p = st.noisy_probs(SPEC, x, **noise)[0] if noise else st.probs(SPEC, x)[0]
    assert body["probs"] == pytest.approx(p.tolist(), abs=1e-6)
    assert body["expvals"] == pytest.approx(st.expvals_from_probs(p).tolist(), abs=1e-6)
    assert body["device"] == ("default.mixed" if noise else "default.qubit")
    assert body["sampled"] is None


@pytest.mark.parametrize("noise", [{}, {"depolarizing": 0.05}])
def test_simulate_shots_are_seeded_and_close_to_exact(client, noise):
    a, b = (simulate(client, shots=20_000, seed=3, **noise).json() for _ in range(2))
    assert a["sampled"] == b["sampled"]
    assert sum(a["sampled"]["counts"]) == 20_000 and len(a["sampled"]["counts"]) == 16
    assert a["sampled"]["expvals"] == pytest.approx(a["expvals"], abs=5 / 20_000**0.5)


@pytest.mark.parametrize(
    "bad",
    [
        {"patch": [0, 0, 0]},
        {"patch": [0, 0, 0, 1.2]},
        {"shots": 100_001},
        {"shots": 0},
        {"depolarizing": -0.1},
        {"surprise": 1},
        {"spec": {**SPEC.to_dict(), "ops": [{"gate": "CNOT", "wires": [1, 1]}]}},
        {"spec": {**SPEC.to_dict(), "ops": [{"gate": "RX", "wires": [0]}]}},
        {"spec": {**SPEC.to_dict(), "ops": [{"gate": "RX", "wires": [0], "param": 1}] * 161}},
    ],
)
def test_simulate_rejects_bad_input(client, bad):
    assert simulate(client, **bad).status_code == 422


# ---- training jobs ------------------------------------------------------------------------------------------


def test_job_streams_epochs_then_the_result(client):
    r = client.post("/jobs/train", json={**TRAIN, "frontend": "q_random"})
    assert r.status_code == 202
    ev = events(client, r.json()["id"])
    assert [k for _, k, _ in ev] == ["queued", "started", "epoch", "epoch", "done"]
    assert [i for i, _, _ in ev] == list(range(5))
    assert [d["epoch"] for _, k, d in ev if k == "epoch"] == [1, 2]
    done = ev[-1][2]
    assert done["test_acc"] > 0.6 and done["n_train"] == 500
    assert sum(map(sum, done["confusion"])) == 200 and len(done["specs"]) == 1


def test_stream_resumes_after_the_last_event_seen(client):
    job = client.post("/jobs/train", json=TRAIN).json()["id"]
    events(client, job)
    assert [k for _, k, _ in events(client, job, **{"Last-Event-ID": "2"})] == ["epoch", "done"]
    r = client.get(f"/jobs/{job}/events", headers={"Last-Event-ID": "4"})
    assert r.status_code == 204  # finished and fully read: EventSource stops reconnecting


def test_identical_requests_share_a_job(client):
    a, b = (client.post("/jobs/train", json=TRAIN).json()["id"] for _ in range(2))
    c = client.post("/jobs/train", json={**TRAIN, "seed": 1}).json()["id"]
    assert a == b != c


def test_job_status_and_unknown_job(client):
    job = client.post("/jobs/train", json=TRAIN).json()["id"]
    events(client, job)
    body = client.get(f"/jobs/{job}").json()
    assert body["status"] == "done" and body["last_event"]["event"] == "done"
    assert (
        client.get("/jobs/nope").status_code == client.get("/jobs/nope/events").status_code == 404
    )


@pytest.mark.parametrize(
    "bad", [{"train_size": 5001}, {"train_size": 10}, {"epochs": 6}, {"depth": 9}, {"dataset": "x"}]
)
def test_training_limits(client, bad):
    assert client.post("/jobs/train", json={**TRAIN, **bad}).status_code == 422


def test_queue_positions_and_full_queue():
    release = threading.Event()

    def blocked(*args):
        release.wait(20)
        return load_synthetic(*args)

    with make_client(load_splits=blocked, max_queue=2) as c:
        post = lambda seed: c.post("/jobs/train", json={**TRAIN, "seed": seed})  # noqa: E731
        first = post(0).json()["id"]
        for _ in range(200):
            if c.get(f"/jobs/{first}").json()["status"] == "running":
                break
            time.sleep(0.02)
        second, third = post(1).json()["id"], post(2).json()["id"]
        full = post(3)
        assert full.status_code == 503 and full.headers["retry-after"]
        assert c.get("/health").json()["jobs"] == {"running": True, "queued": 2, "max_queue": 2}
        release.set()
        assert events(c, second)[-1][1] == "done"
        positions = [d["position"] for _, k, d in events(c, third) if k == "queued"]
        assert positions == [2, 1]


def test_timeout_fails_the_job_and_allows_a_retry():
    with make_client(timeout=0) as c:
        job = c.post("/jobs/train", json=TRAIN).json()["id"]
        _, kind, data = events(c, job)[-1]
        assert kind == "failed" and "stopped after" in data["message"]
        assert c.post("/jobs/train", json=TRAIN).json()["id"] != job


def test_a_crash_is_reported_without_details_and_the_worker_survives():
    calls = []

    def flaky(*args):
        calls.append(args)
        if len(calls) == 1:
            raise RuntimeError("secret path C:/private")
        return load_synthetic(*args)

    with make_client(load_splits=flaky) as c:
        _, kind, data = events(c, c.post("/jobs/train", json=TRAIN).json()["id"])[-1]
        assert kind == "failed" and "secret" not in data["message"]
        assert events(c, c.post("/jobs/train", json=TRAIN).json()["id"])[-1][1] == "done"


# ---- limits and CORS ----------------------------------------------------------------------------------------


def test_rate_limiter_window():
    now = [0.0]
    limiter = RateLimiter(2, 10, clock=lambda: now[0])
    limiter.check("a")
    limiter.check("a")
    limiter.check("b")  # other clients are unaffected
    with pytest.raises(Exception, match="Try again in 10 s"):
        limiter.check("a")
    now[0] = 10.0
    limiter.check("a")


def test_rate_limit_ignores_forged_addresses():
    settings = Settings(simulate_per_minute=2, trusted_proxies=1)
    with make_client(settings) as c:

        def call(forwarded):
            body = {"spec": SPEC.to_dict(), "patch": PATCH}
            return c.post("/simulate", json=body, headers={"X-Forwarded-For": forwarded})

        assert [call(f"{i}.{i}.{i}.{i}, 9.9.9.9").status_code for i in range(3)] == [200, 200, 429]
        assert call("1.1.1.1, 8.8.8.8").status_code == 200


def test_cors_allows_only_the_site_even_on_errors():
    with make_client(Settings(simulate_per_minute=1)) as c:
        ok = c.get("/health", headers={"Origin": ORIGIN})
        assert ok.headers["access-control-allow-origin"] == ORIGIN
        other = c.get("/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in other.headers
        body = {"spec": SPEC.to_dict(), "patch": PATCH}
        c.post("/simulate", json=body)
        limited = c.post("/simulate", json=body, headers={"Origin": ORIGIN})
        assert limited.status_code == 429
        assert limited.headers["access-control-allow-origin"] == ORIGIN
        huge = c.post("/simulate", content=b"x" * 64_001, headers={"Origin": ORIGIN})
        assert huge.status_code == 413
        assert huge.headers["access-control-allow-origin"] == ORIGIN


def test_body_without_a_length_is_refused(client):
    assert client.post("/simulate", content=iter([b"{}"])).status_code == 411
