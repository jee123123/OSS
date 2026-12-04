"""Locate optional resources placed beside the Windows app executable."""

import sys
from pathlib import Path


def bundled_audiveris() -> Path | None:
    if getattr(sys, "frozen", False):
        path = Path(sys.executable).parent / "Audiveris" / "Audiveris.exe"
        if path.is_file():
            return path
    return None


def bundled_tessdata() -> Path | None:
    if getattr(sys, "frozen", False):
        path = Path(sys.executable).parent / "tessdata"
        if (path / "eng.traineddata").is_file():
            return path
    return None
