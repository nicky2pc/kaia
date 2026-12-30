import time
from brainbox.framework.common.streaming import StreamingStorage


class RecordingStorage(StreamingStorage):
    """
    A page writes its recordings here, a part every 0.3 second. If it is reloaded or loses the network during one, nobody
    finishes it, and the speech recognition would wait for the rest for a minute, and the next recordings with it. So it is
    deleted when the next one begins, as the page deletes a cancelled one.
    """
    ABANDONED_AFTER_SECONDS = 3

    def begin_writing(self, filename: str) -> None:
        for recording in list(self.current_chunks):
            path = self._get_path(recording)
            if path.is_file() and time.time() - path.stat().st_mtime > self.ABANDONED_AFTER_SECONDS:
                self.delete(recording)
        super().begin_writing(filename)
