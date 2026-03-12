import json
import threading
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional


class BehaviorLogger:
    """Thread-safe sliding window logger for model behaviors.

    Maintains an in-memory deque of the last N records and mirrors it to disk
    on each append to avoid unbounded log growth.
    """

    def __init__(self, output_path: Path, maxlen: int = 50):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.maxlen = max(1, int(maxlen))
        self._buffer = deque(maxlen=self.maxlen)
        self._lock = threading.Lock()

    def log(self, record: Dict[str, Any]):
        with self._lock:
            self._buffer.append(record)
            self._flush_to_disk()

    def _flush_to_disk(self):
        # Write the entire window as JSON lines for easy tailing
        temp_path = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            for item in self._buffer:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        temp_path.replace(self.output_path)

    def clear(self):
        with self._lock:
            self._buffer.clear()
            if self.output_path.exists():
                try:
                    self.output_path.unlink()
                except OSError:
                    pass


