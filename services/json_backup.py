"""Keep a copy of a damaged JSON data file before the app starts over with an empty one."""

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


def set_aside_damaged(path: Path) -> Path:
    """Rename a damaged file so the next save cannot overwrite it. Returns the new path.

    If the rename fails, the OSError is passed on: stopping is better than losing data.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    backup = path.with_name(f"{path.stem}.damaged-{stamp}{path.suffix}")
    os.replace(path, backup)
    logger.error("%s is damaged and could not be read. It was kept as %s", path.name, backup)
    return backup
