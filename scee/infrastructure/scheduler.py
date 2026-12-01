"""Lightweight periodic job runner (stands in for Airflow/K8s CronJobs)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

from .logging import get_logger

log = get_logger("scee.scheduler")


@dataclass
class Job:
    name: str
    interval_seconds: float
    func: Callable[[], None]
    run_immediately: bool = True


class Scheduler:
    def __init__(self) -> None:
        self._jobs: list[Job] = []
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def add(self, name: str, interval_seconds: float, func: Callable[[], None],
            run_immediately: bool = True) -> None:
        self._jobs.append(Job(name, interval_seconds, func, run_immediately))

    def start(self) -> None:
        self._stop.clear()
        for job in self._jobs:
            thread = threading.Thread(target=self._loop, args=(job,), name=f"job-{job.name}", daemon=True)
            thread.start()
            self._threads.append(thread)
        if self._jobs:
            log.info("scheduler started with %d job(s)", len(self._jobs))

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=2)
        self._threads.clear()

    def _loop(self, job: Job) -> None:
        if job.run_immediately:
            self._run(job)
        while not self._stop.wait(job.interval_seconds):
            self._run(job)

    @staticmethod
    def _run(job: Job) -> None:
        try:
            job.func()
        except Exception:
            log.exception("job %s failed", job.name)
