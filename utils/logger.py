"""
Central logging system.
Emits Qt signals for GUI log window and also prints to console.
"""

from PyQt6.QtCore import QObject, pyqtSignal


class LogEmitter(QObject):
    """Qt signal emitter for log messages. One global instance is used app-wide."""
    message = pyqtSignal(str)

    def emit_log(self, msg: str) -> None:
        self.message.emit(msg)
        print(msg)


_emitter: LogEmitter | None = None


def get_emitter() -> LogEmitter:
    """Return the singleton LogEmitter, creating it if needed."""
    global _emitter
    if _emitter is None:
        _emitter = LogEmitter()
    return _emitter


def log(msg: str) -> None:
    """Emit a log message to both GUI and stdout."""
    get_emitter().emit_log(msg)
