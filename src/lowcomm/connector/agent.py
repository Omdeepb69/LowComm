"""The node agent: runs on each GPU machine and turns it into part of the pool.

Loop: register -> acquire a task -> run its handler -> report the result.
A background thread sends heartbeats naming the leases currently held. The
agent survives everything outside its control:

- network failure: retry with capped, jittered exponential backoff;
- coordinator forgot us (restart, or we were silent too long): register again;
- our lease went stale: drop the result, the coordinator gave the task away;
- the workload raised: report the failure so the task is retried elsewhere.
"""

import logging
import random
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from lowcomm.connector.coordinator import Assignment, Registration
from lowcomm.connector.errors import (
    ConnectorError,
    PayloadTooLarge,
    StaleLease,
    UnknownLease,
    UnknownNode,
)

log = logging.getLogger(__name__)

Handler = Callable[[bytes], bytes]


class NodeAPI(Protocol):
    """What a node needs from a coordinator, in-process or over the network."""

    def register(self, capabilities: Mapping[str, float], kinds: Iterable[str]) -> Registration: ...
    def heartbeat(self, node_id: str, lease_ids: Iterable[str]) -> frozenset[str]: ...
    def acquire(self, node_id: str) -> Assignment | None: ...
    def complete(self, lease_id: str, result: bytes) -> None: ...
    def fail(self, lease_id: str, reason: str) -> None: ...


@dataclass(frozen=True)
class AgentConfig:
    poll_interval: float = 1.0
    """Seconds to wait before asking again when there is no work."""
    retry_min: float = 0.5
    retry_max: float = 30.0
    """Backoff bounds, in seconds, while the coordinator is unreachable."""
    heartbeats_per_ttl: int = 3
    """Heartbeats sent per lease TTL, so one or two lost ones don't cost the lease."""

    def __post_init__(self) -> None:
        if not 0 < self.retry_min <= self.retry_max:
            raise ValueError("need 0 < retry_min <= retry_max")
        if self.poll_interval <= 0 or self.heartbeats_per_ttl < 1:
            raise ValueError("poll_interval and heartbeats_per_ttl must be positive")


class Backoff:
    """Full-jitter exponential backoff: wait a random time up to min(max, min * 2^n)."""

    def __init__(self, low: float, high: float, rng: random.Random) -> None:
        self._low, self._high, self._rng = low, high, rng
        self._failures = 0

    def next(self) -> float:
        ceiling = min(self._high, self._low * 2**self._failures)
        self._failures += 1
        return self._rng.uniform(self._low, ceiling)

    def reset(self) -> None:
        self._failures = 0


class NodeAgent:
    def __init__(
        self,
        api: NodeAPI,
        handlers: Mapping[str, Handler],
        capabilities: Mapping[str, float],
        config: AgentConfig,
        stop: threading.Event,
        rng: random.Random | None = None,
    ) -> None:
        if not handlers:
            raise ValueError("an agent needs at least one workload handler")
        self._api = api
        self._handlers = dict(handlers)
        self._capabilities = dict(capabilities)
        self._config = config
        self._stop = stop
        self._rng = rng or random.Random()
        self._backoff = self._new_backoff()
        # Written by the main loop, read by the heartbeat thread.
        self._lock = threading.Lock()
        self._registration: Registration | None = None
        self._held: set[str] = set()
        # Held leases whose result is being sent. A heartbeat that crosses the send
        # can find the lease already released; that's not a loss.
        self._reporting: set[str] = set()

    def run(self) -> None:
        """Work until ``stop`` is set. A task in progress is finished first.

        Errors the agent has no recovery for (anything but network failures and
        a forgotten registration) propagate, after the heartbeat thread stops.
        """
        exiting = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat_loop, args=(exiting,), name="heartbeat", daemon=True
        )
        heartbeat.start()
        try:
            while not self._stop.is_set():
                self._run_once()
        finally:
            exiting.set()
            heartbeat.join()

    def _run_once(self) -> None:
        try:
            if not self._work():
                self._stop.wait(self._config.poll_interval)
            self._backoff.reset()
        except UnknownNode:
            log.warning("coordinator does not know this node; registering again")
            self._set_registration(None)
        except OSError as e:
            delay = self._backoff.next()
            log.warning("coordinator unreachable (%s); retrying in %.1fs", e, delay)
            self._stop.wait(delay)

    def _work(self) -> bool:
        """Run at most one task. Returns False if there was none."""
        registration = self._registration or self._register()
        assignment = self._api.acquire(registration.node_id)
        if assignment is None:
            return False
        lease_id = assignment.lease_id
        with self._lock:
            self._held.add(lease_id)
        try:
            log.info("running task %s (%s)", assignment.task_id, assignment.kind)
            try:
                result = self._handlers[assignment.kind](assignment.payload)
            except Exception as e:  # a workload bug must not kill the node
                log.exception("task %s failed", assignment.task_id)
                reason = f"{type(e).__name__}: {e}"
                self._report(lease_id, lambda: self._api.fail(lease_id, reason))
            else:
                with self._lock:
                    self._reporting.add(lease_id)
                self._report(lease_id, lambda: self._api.complete(lease_id, result))
        finally:
            with self._lock:
                self._held.discard(lease_id)
                self._reporting.discard(lease_id)
        return True

    def _new_backoff(self) -> Backoff:
        return Backoff(self._config.retry_min, self._config.retry_max, self._rng)

    def _register(self) -> Registration:
        registration = self._api.register(self._capabilities, list(self._handlers))
        log.info("registered as node %s", registration.node_id)
        self._set_registration(registration)
        return registration

    def _set_registration(self, registration: Registration | None) -> None:
        with self._lock:
            self._registration = registration

    def _report(self, lease_id: str, send: Callable[[], None]) -> None:
        """Send a complete/fail, retrying network errors. Both calls are idempotent,
        so retrying after a lost acknowledgement is safe."""
        backoff = self._new_backoff()
        while not self._stop.is_set():
            try:
                send()
                return
            except (StaleLease, UnknownLease):
                log.warning("lease is no longer ours; result discarded")
                return
            except PayloadTooLarge as e:
                # Fail the attempt with the reason, instead of letting the lease
                # expire with a vague "lease expired".
                log.error("result rejected as too large (%s); failing the task", e)
                send = partial(self._api.fail, lease_id, f"result too large: {e}")
            except ConnectorError:
                # Retrying can't fix a rejected report. The lease will expire and
                # the coordinator retries or fails the task.
                log.exception("coordinator rejected the report; giving up on this lease")
                return
            except OSError as e:
                delay = backoff.next()
                log.warning("could not report result (%s); retrying in %.1fs", e, delay)
                self._stop.wait(delay)

    def _heartbeat_loop(self, exiting: threading.Event) -> None:
        last_sent = time.monotonic()
        while not exiting.wait(self._heartbeat_interval()):
            with self._lock:
                registration, held = self._registration, list(self._held)
            if registration is None:
                last_sent = time.monotonic()
                continue
            # Something can starve this thread (CPU oversubscription, code holding
            # the GIL). Report it: early if the delay is under the TTL, otherwise
            # after the fact, since a starved thread can't log until it runs.
            gap = time.monotonic() - last_sent
            if gap > registration.lease_ttl / 2:
                log.warning(
                    "heartbeat delayed %.1fs (lease TTL %.1fs); leases at risk",
                    gap, registration.lease_ttl,
                )  # fmt: skip
            last_sent = time.monotonic()
            try:
                lost = self._api.heartbeat(registration.node_id, held)
            except (OSError, ConnectorError) as e:
                # Never fatal here: the main loop meets the same condition on its
                # next call and handles it there.
                log.warning("heartbeat failed: %s", e)
                continue
            log.debug("heartbeat renewed %d lease(s)", len(held) - len(lost))
            with self._lock:
                # A real loss while reporting shows up as a StaleLease in _report.
                lost = lost - self._reporting
            if lost:
                log.warning("leases lost: %s", sorted(lost))

    def _heartbeat_interval(self) -> float:
        registration = self._registration
        if registration is None:
            return self._config.poll_interval
        return registration.lease_ttl / self._config.heartbeats_per_ttl
