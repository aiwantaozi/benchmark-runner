import asyncio
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from runpy import run_path
import sys
import threading
import time
from collections import deque

import pytest

from guidellm.scheduler.constraints import MinNumberConstraint
from guidellm.scheduler import worker_group

apply_backport = run_path(
    str(Path(__file__).resolve().parents[1] / "hack" / "apply_guidellm_backport.py")
)["apply_backport"]


@pytest.fixture
def patched_worker_group(tmp_path, monkeypatch):
    source = tmp_path / "guidellm" / "scheduler" / "worker_group.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(Path(worker_group.__file__).read_bytes())
    apply_backport(tmp_path)
    spec = spec_from_file_location("guidellm.scheduler._patched_worker_group", source)
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_reapplying_backport_preserves_the_installed_scheduler(
    tmp_path, patched_worker_group
):
    source = Path(patched_worker_group.__file__)
    patched = source.read_bytes()
    apply_backport(tmp_path)
    assert source.read_bytes() == patched


class _Messages:
    def __init__(self, shutdown_event):
        self.shutdown_event = shutdown_event
        self.receive_stopped_event = threading.Event()
        self.buffer_receive_queue = asyncio.Queue()
        self.updates = deque()
        self.final_update = None

    async def get(self, timeout):
        if self.updates:
            return self.updates.popleft()
        await asyncio.sleep(0.001)
        if self.shutdown_event.is_set():
            if self.final_update is not None:
                self.updates.append(self.final_update)
                self.final_update = None
            else:
                self.receive_stopped_event.set()
        raise asyncio.TimeoutError


@pytest.mark.parametrize("late_delivery", [False, True])
def test_benchmark_point_finishes_when_last_callback_precedes_stop_send(
    patched_worker_group, late_delivery
):
    async def run():
        shutdown = threading.Event()
        messages = _Messages(shutdown)
        state = patched_worker_group.WorkerGroupState(
            start_time=time.time(),
            processes=[],
            strategy=None,
            constraints={"min_requests": MinNumberConstraint(args={"count": 100})},
            stop_send_requests_event=threading.Event(),
            send_requests_stopped_event=threading.Event(),
            requests_generated_event=threading.Event(),
            constraint_reached_event=threading.Event(),
            shutdown_event=shutdown,
            error_event=threading.Event(),
            messaging=messages,
        )
        for index in range(101):
            request_id = f"request-{index}"
            state.update_state(
                patched_worker_group.RequestInfo(request_id=request_id, status="queued")
            )
            for status in ("pending", "in_progress", "completed"):
                update = state.received_callback(
                    (
                        None,
                        request_id,
                        patched_worker_group.RequestInfo(
                            request_id=request_id, status=status
                        ),
                    )
                )
            messages.updates.append(update)

        ready = state.update_state()
        assert ready.stop_queueing and ready.stop_processing
        assert ready.state.created_requests == ready.state.processed_requests == 101
        assert ready.state.queued_requests == 0
        assert not state.stop_send_requests_event.is_set()
        assert not shutdown.is_set()

        # The sender resumes after the final callback and stops sending.
        state.stop_send_requests_event.set()
        group = object.__new__(patched_worker_group.WorkerProcessGroup)
        group.state = state
        group.messaging = messages
        group.error_event = state.error_event
        group.shutdown_event = shutdown
        group.constraint_reached_event = state.constraint_reached_event
        group.requests_generated_event = state.requests_generated_event
        if late_delivery:
            messages.final_update = messages.updates.pop()

        results = [update async for update in group.request_updates()]
        assert len(results) == 101
        assert state.requests_generated_event.is_set()
        assert shutdown.is_set()

    asyncio.run(asyncio.wait_for(run(), timeout=1))
