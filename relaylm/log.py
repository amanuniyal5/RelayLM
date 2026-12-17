"""One log format for every RelayLM process."""

import logging
import os


def setup(name: str, level: str | None = None) -> logging.Logger:
    logging.basicConfig(
        level=level or os.environ.get("RELAYLM_LOG", "INFO"),
        format=f"%(asctime)s.%(msecs)03d %(levelname)-7s [{name}] %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)
