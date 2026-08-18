import json
import logging
import sys
from typing import Any

from app.config import settings

logger = logging.getLogger("gameshield")
logger.setLevel(settings.log_level.upper())

if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        json.dumps({
            "level": "%(levelname)s",
            "message": "%(message)s",
            "module": "%(module)s",
            "function": "%(funcName)s",
        }) if settings.environment == "production" else "%(levelname)s: %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
