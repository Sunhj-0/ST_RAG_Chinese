import logging
from datetime import date
from pathlib import Path

from .config import Config


class ConfiguredHandler(logging.Handler):
    """每次输出前检查配置，关闭日志时不创建日志文件。"""

    def __init__(self):
        super().__init__()
        self.console = logging.StreamHandler()
        self.file = None
        self.formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
        )
        self.console.setFormatter(self.formatter)

    def emit(self, record):
        if not Config.LOG_ENABLED:
            self.close_file()
            return
        if record.levelno >= Config.LOG_CONSOLE_LEVEL:
            self.console.emit(record)
        if record.levelno >= Config.LOG_FILE_LEVEL:
            path = Path(Config.LOG_DIR) / f"{record.name}_{date.today():%Y%m%d}.log"
            try:
                if self.file is None or Path(self.file.baseFilename) != path:
                    self.close_file()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    self.file = logging.FileHandler(path, encoding="utf-8")
                    self.file.setFormatter(self.formatter)
                self.file.emit(record)
            except OSError:
                self.handleError(record)

    def close_file(self):
        if self.file:
            self.file.close()
            self.file = None

    def close(self):
        self.close_file()
        super().close()


logger = logging.getLogger("ST_RAG")
logger.setLevel(logging.DEBUG)
logger.propagate = False
if not logger.handlers:
    logger.addHandler(ConfiguredHandler())
