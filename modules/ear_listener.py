"""Names the calibrated listener (`ear_listener`) before the app imports its ear.

`modules/ear` fixes its critical playback level when it is imported, from $AI_RESTORE_LISTENER. The app's own modules
import the ear at their top, so naming the listener after they load is too late: v1.5.1 judged every tape at the
unmeasured 75 dB SPL and not at the listener's 86.8. The app therefore imports this module before any of them, and it
names the listener as it loads. Only the app does so: a script or a test that imports it keeps the level it chose.
"""

import os
import sys
from pathlib import Path

from modules.config import EAR_LISTENER
from modules.ear import playback_calibration

APP_SCRIPT = "restore_audio_hybrid.py"


def select(listener, environ=None):
    """Sets $AI_RESTORE_LISTENER to `listener`.

    A name already set wins, and a listener the calibration file does not hold leaves the unmeasured 75 dB SPL.
    """
    environ = os.environ if environ is None else environ
    if environ.get(playback_calibration.LISTENER_ENV) or not listener:
        return
    try:
        record = playback_calibration.latest_for(playback_calibration.read(), listener)
        playback_calibration.usable(record, listener, playback_calibration.CALIBRATION_PATH)
    except (playback_calibration.CalibrationError, OSError):
        return
    environ[playback_calibration.LISTENER_ENV] = listener


def is_app(main):
    """Whether the running program is the app itself, by the file its `__main__` was started from."""
    return Path(getattr(main, "__file__", None) or "").name == APP_SCRIPT


if is_app(sys.modules.get("__main__")):
    select(EAR_LISTENER)
