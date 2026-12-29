from collections import deque
import logging


class BufferingHandler(logging.Handler):
    def __init__(self, tail_size: int = 20):
        """
        Keeps the latest records, and all errors.

        :param tail_size: How many of the latest records to keep.
        """
        super().__init__(level=logging.NOTSET)
        self._tail: deque[logging.LogRecord] = deque(maxlen=tail_size)
        # Kept separately, since many later records would push them out of the others
        self._errors: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        record.getMessage()
        if not getattr(record, 'not_live', False):
            self._tail.append(record)
        if record.levelno >= logging.ERROR:
            self._errors.append(record)

    def clear(self) -> None:
        self._tail.clear()
        self._errors.clear()

    def tail_records(self) -> list[logging.LogRecord]:
        """The latest records, without those that aren't for live displays (:data:`~xtl.jobs.logging.NOT_LIVE`)."""
        return list(self._tail)

    def errors(self) -> list[logging.LogRecord]:
        """All records of errors."""
        return list(self._errors)
