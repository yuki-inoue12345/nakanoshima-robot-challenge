"""Camera V8 terminal result sound without camera ownership.

Runs an independent non-blocking audio player after successful terminal
ROS publication.  Never publishes navigation messages or opens the camera.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any

PERSON_SEARCH_NOTIFICATION_PLAYER = Path("/usr/bin/cvlc")
V8_PERSON_SEARCH_SOUND = Path(__file__).resolve().parent / "sounds" / "person_found.wav"
PERSON_SEARCH_FOUND_SOUND = V8_PERSON_SEARCH_SOUND
PERSON_SEARCH_NOT_FOUND_SOUND = V8_PERSON_SEARCH_SOUND


def play_person_search_notification(status: Any, logger: Any) -> bool:
    """Play the shared V8 success/normal-failure sound; stay silent on errors."""
    normalized_status = str(status or "").strip().upper()
    if normalized_status == "FOUND_FRONT_PHOTO":
        sound_path = PERSON_SEARCH_FOUND_SOUND
    elif normalized_status == "NOT_FOUND_OR_NOT_FRONT":
        sound_path = PERSON_SEARCH_NOT_FOUND_SOUND
    else:
        return False

    def warn(message: str) -> None:
        try:
            logger.warning(message)
        except Exception:
            pass

    if not sound_path.is_file():
        warn(f"person search notification sound is missing: {sound_path}")
        return False
    if not PERSON_SEARCH_NOTIFICATION_PLAYER.is_file() or not os.access(
        PERSON_SEARCH_NOTIFICATION_PLAYER, os.X_OK
    ):
        warn(
            "person search notification player is unavailable: "
            f"{PERSON_SEARCH_NOTIFICATION_PLAYER}"
        )
        return False
    try:
        subprocess.Popen(
            [
                str(PERSON_SEARCH_NOTIFICATION_PLAYER),
                "--play-and-exit",
                "--no-video",
                "--quiet",
                str(sound_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    except Exception as exc:
        warn(f"person search notification playback failed: {exc}")
        return False
    return True
