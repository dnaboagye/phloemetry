"""Background worker for analysis so the GUI stays responsive with a live bar.

Analysis (single image or a folder) is CPU-bound NumPy/ONNX work. Running it on a
:class:`QThread` keeps the event loop free, so the progress ribbon animates and the
window stays interactive. The job is a plain callable that receives an ``emit``
callback ``emit(percent, label)``; the worker forwards those to the GUI thread via
a signal (Qt queues cross-thread signal delivery), so the job never touches widgets.
"""

from __future__ import annotations

import traceback
from typing import Callable

from PySide6.QtCore import QThread, Signal


class AnalysisWorker(QThread):
    """Run ``job(emit)`` off the GUI thread.

    ``job`` returns any result object, delivered via :attr:`finished_ok`. Progress
    reported through the injected ``emit(percent, label)`` is relayed on
    :attr:`progress`. Exceptions are caught and reported on :attr:`failed` (the
    thread never crashes the app).
    """

    progress = Signal(int, str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, job: Callable[[Callable[[int, str], None]], object], parent=None):
        super().__init__(parent)
        self._job = job

    def _report(self, percent: int, label: str = "") -> None:
        self.progress.emit(int(percent), str(label))

    def run(self) -> None:            # executes on the worker thread
        try:
            result = self._job(self._report)
        except Exception as exc:      # noqa: BLE001 - report, never crash the GUI
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.finished_ok.emit(result)
