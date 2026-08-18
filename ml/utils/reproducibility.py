import logging
import os
import platform
from datetime import datetime
from typing import Any

import numpy as np

logger = logging.getLogger("gameshield.ml.reproducibility")


def set_random_seeds(seed: int) -> None:
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    logger.info("Random seeds set", extra={"seed": seed})


def get_environment_info() -> dict[str, Any]:
    """Collect environment information for reproducibility."""
    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "timestamp": datetime.utcnow().isoformat(),
    }
    packages = ["numpy", "scikit-learn", "pandas", "torch", "tensorflow", "transformers"]
    for pkg in packages:
        try:
            mod = __import__(pkg)
            version = getattr(mod, "__version__", "unknown")
            info[f"{pkg}_version"] = version
        except ImportError:
            info[f"{pkg}_version"] = "not_installed"
    return info
