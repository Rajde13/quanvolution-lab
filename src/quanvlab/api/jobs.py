"""Training jobs: one worker thread, a short queue, and an event log per job that clients stream.

Every event is kept, so a client that connects late or reconnects gets the whole story from where it left off.
"""

from __future__ import annotations

import logging
import math
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Condition, Thread

from ..data import Splits, dataset_splits
from ..train import RunConfig, run
from .schemas import TrainIn

log = logging.getLogger("quanvlab.api")

LEARNING_RATE = 3e-3
BATCH_SIZE = 32  # small, so a few epochs on a few thousand images are enough steps to learn
KEEP_FINISHED = 100

LoadSplits = Callable[[str, int, int], Splits]


class QueueFull(Exception):
    pass


class JobTimeout(Exception):
    pass


@dataclass
class Job:
    id: str
    request: TrainIn
    status: str = "queued"  # queued -> running -> done | failed
    events: list[tuple[str, dict]] = field(default_factory=list)

    @property
    def finished(self) -> bool:
        return self.status in ("done", "failed")

    def emit(self, kind: str, data: dict) -> None:
        self.events.append((kind, data))


def job_config(req: TrainIn) -> RunConfig:
    return RunConfig(
        experiment="lab",
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        max_epochs=req.epochs,
        min_steps=0,  # the visitor chose the number of epochs, so train exactly that long
        patience=req.epochs + 1,
        **req.model_dump(exclude={"epochs"}),
    )


class JobManager:
    def __init__(
        self,
        load_splits: LoadSplits = dataset_splits,
        max_queue: int = 5,
        timeout: float = 120.0,
    ):
        self.load_splits, self.max_queue, self.timeout = load_splits, max_queue, timeout
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._by_request: dict[TrainIn, str] = {}
        self._queue: list[Job] = []
        self._running: Job | None = None
        self._stop = False
        self._cond = Condition()
        self._thread: Thread | None = None

    # ---- called by the web server ---------------------------------------------------------------------------

    def start(self) -> None:
        self._stop = False
        self._thread = Thread(target=self._work, name="train-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=10)

    def submit(self, req: TrainIn) -> Job:
        """Queue a job. Runs are deterministic, so an identical request gets the existing job back."""
        with self._cond:
            if (known := self._by_request.get(req)) is not None:
                return self._jobs[known]
            if len(self._queue) >= self.max_queue:
                raise QueueFull
            job = Job(secrets.token_urlsafe(9), req)
            self._jobs[job.id] = job
            self._by_request[req] = job.id
            self._queue.append(job)
            job.emit("queued", {"position": len(self._queue) - (self._running is None)})
            self._forget_old_jobs()
            self._cond.notify_all()
            return job

    def get(self, job_id: str) -> Job | None:
        with self._cond:
            return self._jobs.get(job_id)

    def stats(self) -> dict:
        with self._cond:
            return {"running": self._running is not None, "queued": len(self._queue)}

    # ---- worker ---------------------------------------------------------------------------------------------

    def _forget_old_jobs(self) -> None:
        finished = [j for j in self._jobs.values() if j.finished]
        for job in finished[: max(0, len(finished) - KEEP_FINISHED)]:
            del self._jobs[job.id]
            if self._by_request.get(job.request) == job.id:
                del self._by_request[job.request]

    def _work(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._queue or self._stop)
                if self._stop:
                    return
                job = self._running = self._queue.pop(0)
                job.status = "running"
                for i, waiting in enumerate(self._queue, 1):
                    waiting.emit("queued", {"position": i})
            kind, data = self._train(job)
            with self._cond:
                if kind == "failed":  # let the same request be tried again
                    self._by_request.pop(job.request, None)
                job.emit(kind, data)
                job.status = kind
                self._running = None

    def _train(self, job: Job) -> tuple[str, dict]:
        cfg = job_config(job.request)
        steps_per_epoch = math.ceil(cfg.train_size / cfg.batch_size)
        started = time.monotonic()

        def on_step(step: int, total: int) -> None:
            if self._stop or time.monotonic() - started > self.timeout:
                raise JobTimeout

        def on_eval(point: dict) -> None:
            job.emit("epoch", {**point, "epoch": round(point["epoch"]), "epochs": cfg.max_epochs})

        job.emit("started", {"epochs": cfg.max_epochs, "steps": steps_per_epoch * cfg.max_epochs})
        try:
            splits = self.load_splits(cfg.dataset, cfg.seed, cfg.train_size)
            result = run(
                cfg, splits=splits, on_step=on_step, on_eval=on_eval, eval_every=steps_per_epoch
            )
        except JobTimeout:
            return "failed", {
                "message": f"Training was stopped after {self.timeout:.0f} s. Try fewer images or epochs."
            }
        except Exception:
            log.exception("training job %s failed", job.id)
            return "failed", {"message": "Training failed on the server. Please try again."}
        keep = ("best_val_acc", "test_acc", "test_loss", "confusion", "n_train")
        return "done", {
            **{k: result[k] for k in keep},
            "trainable_params": result["trainable_params"],
            "seconds": result["seconds"],
            "specs": result["specs"],
        }
