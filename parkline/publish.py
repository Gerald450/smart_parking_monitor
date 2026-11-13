import threading
from datetime import datetime

from parkline.files import save_json_safely


class LatestPublisher:
    """Write the newest status document, retrying only temporary file errors."""

    def __init__(self, path, max_attempts=3, retry_seconds=0.25, write=None):
        self.path = path
        self.max_attempts = max(1, int(max_attempts))
        self.retry_seconds = max(0, float(retry_seconds))
        self._write_fn = write or self._write_file
        self._lock = threading.Lock()
        self._pending = None
        self._attempts = 0
        self._permanent = False
        self._closed = False
        self.last_error = None
        self._cancel = threading.Event()
        self._wake = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._thread = None

    def publish(self, document):
        if not isinstance(document, dict):
            raise TypeError("Status must be a JSON object.")

        with self._lock:
            if self._closed:
                return False
            self._pending = document
            self._attempts = 0
            self._permanent = False
            self.last_error = None
            self._idle.clear()
            thread = self._thread
            if thread is None or not thread.is_alive():
                self._cancel.clear()
                self._thread = threading.Thread(
                    target=self._loop,
                    name="parkline-publisher",
                    daemon=True,
                )
                self._thread.start()

        self._wake.set()
        return True

    def close(self):
        with self._lock:
            self._closed = True
        self._cancel.set()
        self._wake.set()

        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)

        with self._lock:
            pending = self._pending
            permanent = self._permanent
            self._pending = None

        if pending is not None and not permanent:
            try:
                self._write_fn(pending, self.path)
                with self._lock:
                    self.last_error = None
            except (OSError, ValueError, TypeError) as error:
                with self._lock:
                    self.last_error = str(error)

        self._idle.set()

    def wait_until_idle(self, timeout):
        return self._idle.wait(timeout)

    def _write_file(self, document, path):
        payload = dict(document)
        payload["published_at"] = datetime.now().isoformat(timespec="seconds")
        save_json_safely(payload, path)

    def _loop(self):
        while not self._cancel.is_set():
            self._wake.wait(0.5)
            self._wake.clear()
            if self._cancel.is_set():
                break
            self._drain()
        self._idle.set()

    def _drain(self):
        while not self._cancel.is_set():
            with self._lock:
                document = self._pending
                attempts = self._attempts
                permanent = self._permanent

            if document is None or permanent:
                self._idle.set()
                return

            if attempts >= self.max_attempts:
                with self._lock:
                    if self._pending is document:
                        self._pending = None
                        self.last_error = self.last_error or "Could not save the latest results."
                self._idle.set()
                return

            try:
                self._write_fn(document, self.path)
            except (ValueError, TypeError) as error:
                with self._lock:
                    if self._pending is document:
                        self._pending = None
                        self._permanent = True
                        self.last_error = str(error)
                self._idle.set()
                return
            except OSError as error:
                with self._lock:
                    if self._pending is not document:
                        continue
                    self._attempts += 1
                    attempts_now = self._attempts
                    self.last_error = str(error)
                    if attempts_now >= self.max_attempts:
                        self._pending = None

                if attempts_now >= self.max_attempts:
                    self._idle.set()
                    return
                if self._cancel.wait(self.retry_seconds):
                    return
                continue
            else:
                with self._lock:
                    if self._pending is document:
                        self._pending = None
                        self._attempts = 0
                        self.last_error = None
                        self._idle.set()
                        return
