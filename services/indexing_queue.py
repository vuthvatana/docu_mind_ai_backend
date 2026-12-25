"""Indexes documents in a few threads of its own, so uploads never slow down the rest of the app.

FastAPI's background tasks share their threads with the requests: when some 40 documents were
being indexed at once, every page had to wait. Users take turns here, one document each, so
somebody with a hundred files does not keep the others waiting.
"""

import logging
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable

from config import settings
from services import ingestion_service

logger = logging.getLogger(__name__)


class IndexingQueue:
    def __init__(self, work: Callable[[str], None], workers: int) -> None:
        self._work = work
        self._workers = workers
        self._started = 0
        self._waiting: OrderedDict[str, deque[str]] = OrderedDict()  # owner -> document ids
        self._changed = threading.Condition()

    def add(self, owner_id: str, document_ids: Iterable[str]) -> None:
        with self._changed:
            ids = list(document_ids)
            if ids:
                self._waiting.setdefault(owner_id, deque()).extend(ids)
            while self._started < self._workers:
                self._started += 1
                # Daemon threads: a restart does not wait for them. What was interrupted is
                # cleaned up at the next start (recover_interrupted).
                threading.Thread(target=self._run, name=f"indexing-{self._started}", daemon=True).start()
            self._changed.notify(len(ids))

    def _next(self) -> str:
        with self._changed:
            while not self._waiting:
                self._changed.wait()
            owner_id, ids = self._waiting.popitem(last=False)
            document_id = ids.popleft()
            if ids:
                self._waiting[owner_id] = ids  # to the end: the next user goes first
            return document_id

    def _run(self) -> None:
        while True:
            document_id = self._next()
            try:
                self._work(document_id)
            except Exception:  # the thread must live on for the other documents
                logger.exception("Could not index document %s", document_id)


queue = IndexingQueue(
    lambda document_id: ingestion_service.process_document(document_id), settings.indexing_workers
)
