"""The FastAPI app. Run it locally with ``uv run uvicorn quanvlab.api.app:app --port 7860``.

=========================  ==================================================================
``GET /health``            versions, limits and queue length; the site calls it to see if the API is awake
``POST /simulate``         one 2x2 patch through a circuit in PennyLane, with optional noise and shots
``POST /jobs/train``       queue a small training run, returns its id
``GET /jobs/{id}``         where a job is now
``GET /jobs/{id}/events``  the job's progress as Server-Sent Events
=========================  ==================================================================
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import pennylane as qml
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse

from .. import __version__, sim_pennylane
from .. import sim_torch as st
from .jobs import Job, JobManager, QueueFull
from .limits import BodySizeLimit, RateLimiter, client_ip
from .schemas import LIMITS, SimulateIn, TrainIn

DEFAULT_ORIGINS = "https://rajde13.github.io,http://localhost:5173,http://localhost:4173"
POLL_SECONDS = 0.2
HEARTBEAT_SECONDS = 15.0


@dataclass(frozen=True)
class Settings:
    origins: tuple[str, ...] = tuple(DEFAULT_ORIGINS.split(","))
    trusted_proxies: int = 0  # how many proxies in front of the server append to X-Forwarded-For
    simulate_per_minute: int = 60
    trains_per_10_minutes: int = 10
    max_body_bytes: int = 64_000

    @staticmethod
    def from_env() -> Settings:
        origins = os.environ.get("QUANVLAB_CORS_ORIGINS", DEFAULT_ORIGINS).split(",")
        return Settings(
            origins=tuple(o.strip() for o in origins if o.strip()),
            trusted_proxies=int(os.environ.get("QUANVLAB_TRUSTED_PROXIES", "0")),
        )


def sse(event_id: int, kind: str, data: dict) -> str:
    return f"id: {event_id}\nevent: {kind}\ndata: {json.dumps(data)}\n\n"


async def job_stream(job: Job, start: int) -> AsyncIterator[str]:
    """Events from index ``start`` on, then new ones as they happen, until the job has finished."""
    i, quiet_since = start, time.monotonic()
    while True:
        finished = (
            job.finished
        )  # read before the events: the last event is added before the status changes
        while i < len(job.events):
            yield sse(i, *job.events[i])
            i, quiet_since = i + 1, time.monotonic()
        if finished:
            return
        if time.monotonic() - quiet_since > HEARTBEAT_SECONDS:
            yield ": still here\n\n"  # keeps proxies from closing a quiet connection
            quiet_since = time.monotonic()
        await asyncio.sleep(POLL_SECONDS)


def create_app(settings: Settings | None = None, jobs: JobManager | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    jobs = jobs or JobManager()
    simulate_limit = RateLimiter(settings.simulate_per_minute, 60)
    train_limit = RateLimiter(settings.trains_per_10_minutes, 600)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        jobs.start()
        yield
        await asyncio.to_thread(jobs.stop)

    app = FastAPI(title="Quanvolution Lab API", version=__version__, lifespan=lifespan)
    app.add_middleware(BodySizeLimit, max_bytes=settings.max_body_bytes)
    app.add_middleware(  # added last = outermost, so error responses carry the CORS headers too
        CORSMiddleware,
        allow_origins=list(settings.origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Last-Event-ID"],
        expose_headers=["Retry-After"],
    )

    def find(job_id: str) -> Job:
        if (job := jobs.get(job_id)) is None:
            raise HTTPException(404, "This job does not exist or has expired.")
        return job

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "pennylane": qml.version(),
            "jobs": {**jobs.stats(), "max_queue": jobs.max_queue},
            "limits": LIMITS,
        }

    @app.post("/simulate")
    def simulate(body: SimulateIn, request: Request) -> dict:
        simulate_limit.check(client_ip(request, settings.trusted_proxies))
        spec, noise = body.spec.to_spec(), (body.depolarizing, body.readout)
        t0 = time.perf_counter()
        noisy = any(noise)
        probs = (
            sim_pennylane.noisy_probs(spec, body.patch, *noise)
            if noisy
            else sim_pennylane.probs(spec, body.patch)
        )
        out = {
            "probs": probs.tolist(),
            "expvals": st.expvals_from_probs(torch.from_numpy(probs)).tolist(),
            "sampled": None,
        }
        if body.shots:
            counts = sim_pennylane.counts(spec, body.patch, body.shots, *noise, seed=body.seed)
            freq = torch.tensor(counts, dtype=torch.float64) / body.shots
            out["sampled"] = {
                "shots": body.shots,
                "counts": counts,
                "expvals": st.expvals_from_probs(freq).tolist(),
            }
        out["device"] = "default.mixed" if noisy else "default.qubit"
        out["pennylane"] = qml.version()
        out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out

    @app.post("/jobs/train", status_code=202)
    def train(body: TrainIn, request: Request) -> dict:
        train_limit.check(client_ip(request, settings.trusted_proxies))
        try:
            job = jobs.submit(body)
        except QueueFull:
            raise HTTPException(
                503, "The training queue is full. Try again in a minute.", {"Retry-After": "60"}
            ) from None
        return {"id": job.id, "status": job.status}

    @app.get("/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        job = find(job_id)
        kind, data = job.events[-1]
        return {
            "id": job.id,
            "status": job.status,
            "request": job.request.model_dump(),
            "last_event": {"event": kind, "data": data},
        }

    @app.get("/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request) -> Response:
        job = find(job_id)
        last = request.headers.get("last-event-id", "")
        start = int(last) + 1 if last.isdecimal() else 0
        if job.finished and start >= len(job.events):
            return Response(status_code=204)  # tells the browser's EventSource to stop reconnecting
        return StreamingResponse(
            job_stream(job, start),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
