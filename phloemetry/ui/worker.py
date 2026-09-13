"""Background worker for analysis so the GUI stays responsive with a live bar.

Analysis (single image or a folder) is CPU-bound NumPy/ONNX work. Running it on a
:class:`QThread` keeps the event loop free, so the progress ribbon animates and the
window stays interactive. The job is a plain callable that receives an ``emit``
callback ``emit(percent, label)``; the worker forwards those to the GUI thread via
a signal (Qt queues cross-thread signal delivery), so the job never touches widgets.

Cancellation is cooperative and rides on the same callback: once :meth:`cancel`
has been called, the next ``emit`` raises :class:`Cancelled` inside the job. Every
job already reports progress at its natural checkpoints (per image in a batch,
per phase in a single analysis), so all of them become cancellable at exactly
those points without any change to the job itself. Work completed before the
cancel point stands: a batch that saved twelve results keeps twelve results.
"""

from __future__ import annotations

import traceback
from typing import Callable

from PySide6.QtCore import QThread, Signal


class Cancelled(BaseException):
    """Raised inside a job, from ``emit``, once the user has asked to stop.

    A ``BaseException`` on purpose: batch jobs wrap each image in
    ``except Exception`` to log a failure and move on, and a cancel must never be
    mistaken for one of those. Deriving from ``Exception`` would let a job that
    passes ``emit`` down into the per-image analysis swallow the stop, record
    "Cancelled" against every remaining image, and run to the end anyway.
    """


class AnalysisWorker(QThread):
    """Run ``job(emit)`` off the GUI thread.

    ``job`` returns any result object, delivered via :attr:`finished_ok`. Progress
    reported through the injected ``emit(percent, label)`` is relayed on
    :attr:`progress`. Exceptions are caught and reported on :attr:`failed` (the
    thread never crashes the app). A cancelled job reports on :attr:`cancelled`
    with ``partial``, an object the job can keep its running tally in so the
    caller can say how much was done.
    """

    progress = Signal(int, str)
    finished_ok = Signal(object)
    failed = Signal(str)
    cancelled = Signal(object)

    def __init__(self, job: Callable[[Callable[[int, str], None]], object],
                 parent=None, *, partial: object = None):
        super().__init__(parent)
        self._job = job
        self._cancel = False
        self.partial = partial if partial is not None else {}

    def cancel(self) -> None:
        """Ask the job to stop at its next progress checkpoint."""
        self._cancel = True

    @property
    def cancel_requested(self) -> bool:
        return self._cancel

    def _report(self, percent: int, label: str = "") -> None:
        if self._cancel:
            raise Cancelled()
        self.progress.emit(int(percent), str(label))

    def run(self) -> None:            # executes on the worker thread
        try:
            result = self._job(self._report)
        except Cancelled:
            self.cancelled.emit(self.partial)
            return
        except Exception as exc:      # noqa: BLE001 - report, never crash the GUI
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.finished_ok.emit(result)
