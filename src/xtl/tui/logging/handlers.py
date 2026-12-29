from collections import deque
import contextlib
import logging


class BufferingHandler(logging.Handler):
    def __init__(self, tail_size: int = 20):
        super().__init__(level=logging.NOTSET)
        self._records: deque[logging.LogRecord] = deque(maxlen=10_000)  # NB: Limit the maximum number of stored records
        self._tail: deque[logging.LogRecord] = deque(maxlen=tail_size)
        # Kept separately, since many later records would push them out of the others
        self._errors: list[logging.LogRecord] = []

    @property
    def has_records(self) -> bool:
        return len(self._records) > 0

    def emit(self, record: logging.LogRecord) -> None:
        record.getMessage()
        self._records.append(record)
        if not getattr(record, 'not_live', False):
            self._tail.append(record)
        if record.levelno >= logging.ERROR:
            self._errors.append(record)

    def clear(self) -> None:
        self._records.clear()
        self._tail.clear()
        self._errors.clear()

    def flush_to(self, handler: logging.Handler) -> None:
        for record in self._records:
            with contextlib.suppress(Exception):
                handler.handle(record)
        self._records.clear()

    def tail_records(self) -> list[logging.LogRecord]:
        """The latest records, without those that aren't for live displays (:data:`~xtl.jobs.logging.NOT_LIVE`)."""
        return list(self._tail)
