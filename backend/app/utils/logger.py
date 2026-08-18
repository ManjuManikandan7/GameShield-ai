import logging
import sys
from typing import Any

from app.config import settings


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("gameshield")
    logger.setLevel(settings.ENVIRONMENT.upper())

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(levelname)s: %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logging()
