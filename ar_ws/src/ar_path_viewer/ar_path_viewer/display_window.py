"""Resizable OpenCV display and mouse controls kept outside recorded pixels."""

from functools import lru_cache
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np


WINDOW_NAME = "AR Path Viewer"
F11_KEY_CODES = {0x007A0000, 0x0000FFC8, 0x0100003A}
ACTION_VIEW_LOG = "view_log"
ACTION_COPY_LOG = "copy_log"
ACTION_TOGGLE_ROBOT_VIEW = "toggle_robot_view"
CONTROL_BAR_HEIGHT = 64
_JAPANESE_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)


class DisplayWindowClosed(RuntimeError):
    """The operator closed the HighGUI window using the window manager."""


def is_fullscreen_key(key_code: int) -> bool:
    if key_code is None or key_code < 0:
        return False
    return (int(key_code) & 0xFFFFFFFF) in F11_KEY_CODES


def fit_frame_to_window(
    frame: np.ndarray, window_width: int, window_height: int
) -> np.ndarray:
    """Resize with letterboxing so the source aspect ratio is preserved."""
    if frame.ndim != 3 or frame.shape[0] < 1 or frame.shape[1] < 1:
        raise ValueError("display frame must be a non-empty HxWxC image")
    width, height = int(window_width), int(window_height)
    if width < 1 or height < 1:
        return frame.copy()
    scale = min(width / frame.shape[1], height / frame.shape[0])
    resized_width = max(1, min(width, int(round(frame.shape[1] * scale))))
    resized_height = max(1, min(height, int(round(frame.shape[0] * scale))))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=interpolation)
    canvas = np.zeros((height, width, frame.shape[2]), dtype=frame.dtype)
    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    canvas[y:y + resized_height, x:x + resized_width] = resized
    return canvas


def _fit_frame_geometry(
    source_width: int,
    source_height: int,
    window_width: int,
    window_height: int,
) -> tuple[float, int, int, int, int]:
    """Return scale, offset and fitted size used by ``fit_frame_to_window``."""
    scale = min(window_width / source_width, window_height / source_height)
    fitted_width = max(1, min(window_width, int(round(source_width * scale))))
    fitted_height = max(1, min(window_height, int(round(source_height * scale))))
    return (
        scale,
        (window_width - fitted_width) // 2,
        (window_height - fitted_height) // 2,
        fitted_width,
        fitted_height,
    )


@lru_cache(maxsize=1)
def _japanese_font():
    """Load an optional Japanese font once; callers retain an ASCII fallback."""
    freetype = getattr(cv2, "freetype", None)
    if freetype is None:
        return None
    for font_path in _JAPANESE_FONT_CANDIDATES:
        if not Path(font_path).is_file():
            continue
        try:
            font = freetype.createFreeType2()
            font.loadFontData(fontFileName=font_path, id=0)
            return font
        except (AttributeError, RuntimeError, cv2.error):
            continue
    return None


def _draw_button_label(
    canvas: np.ndarray,
    rectangle: tuple[int, int, int, int],
    japanese: str,
    fallback: str,
) -> None:
    x1, top, x2, bottom = rectangle
    button_width = max(1, x2 - x1)
    button_height = max(1, bottom - top)
    font_height = max(12, min(22, button_height - 16))
    font = _japanese_font()
    if font is not None:
        try:
            mask = _freetype_text_mask(japanese, font_height)
            _paint_centered_mask(
                canvas, rectangle, mask, (245, 245, 245)
            )
            return
        except (AttributeError, RuntimeError, cv2.error):
            pass
    mask = _hershey_text_mask(fallback, font_height)
    _paint_centered_mask(
        canvas, (x1, top, x1 + button_width, top + button_height),
        mask, (245, 245, 245),
    )


def draw_localized_label(
    canvas: np.ndarray,
    rectangle: tuple[int, int, int, int],
    japanese: str,
    fallback: str,
    color: tuple[int, int, int],
    font_height: int,
) -> bool:
    """Draw centered Japanese text when available, otherwise an ASCII fallback.

    Returns ``True`` only when the Japanese FreeType path was used.  Rendering
    remains dependency-free on systems whose OpenCV lacks ``cv2.freetype``.
    """
    font = _japanese_font()
    if font is not None:
        try:
            _paint_centered_mask(
                canvas, rectangle,
                _freetype_text_mask(japanese, max(8, int(font_height))),
                color,
            )
            return True
        except (AttributeError, RuntimeError, cv2.error):
            pass
    # Optional cached Pillow fallback on systems without cv2.freetype.
    # Missing Pillow or a CJK system font still leaves the ASCII fallback.
    try:
        mask = _pillow_japanese_mask(japanese, max(8, int(font_height)))
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    else:
        _paint_centered_mask(canvas, rectangle, mask, color)
        return True
    mask = _hershey_text_mask(fallback, max(8, int(font_height)))
    _paint_centered_mask(canvas, rectangle, mask, color)
    return False


@lru_cache(maxsize=64)
def _pillow_japanese_mask(text: str, font_height: int) -> np.ndarray:
    """Render cached Japanese glyph ink using installed system CJK fonts."""
    from PIL import Image, ImageDraw, ImageFont

    for font_path in _JAPANESE_FONT_CANDIDATES:
        if not Path(font_path).is_file():
            continue
        try:
            font = ImageFont.truetype(font_path, font_height)
            left, top, right, bottom = font.getbbox(text)
            image = Image.new(
                "L", (max(1, right - left + 8), max(1, bottom - top + 8)), 0
            )
            ImageDraw.Draw(image).text(
                (4 - left, 4 - top), text, font=font, fill=255
            )
            return _crop_nonzero(np.asarray(image))
        except (OSError, ValueError):
            continue
    raise RuntimeError("no working CJK system font for Pillow")


@lru_cache(maxsize=16)
def _freetype_text_mask(text: str, font_height: int) -> np.ndarray:
    """Rasterize and crop actual ink so ascenders/descenders center correctly."""
    font = _japanese_font()
    if font is None:
        raise RuntimeError("Japanese FreeType font is unavailable")
    (text_width, text_height), baseline = font.getTextSize(text, font_height, -1)
    padding = max(4, font_height)
    image = np.zeros(
        (
            max(1, text_height + baseline + padding * 3),
            max(1, text_width + padding * 2),
            3,
        ),
        dtype=np.uint8,
    )
    font.putText(
        image, text, (padding, padding), font_height, (255, 255, 255),
        -1, cv2.LINE_AA, False,
    )
    mask = np.max(image, axis=2)
    return _crop_nonzero(mask)


@lru_cache(maxsize=16)
def _hershey_text_mask(text: str, font_height: int) -> np.ndarray:
    """Rasterize the ASCII fallback and crop its real baseline-dependent bounds."""
    font_scale = max(0.38, float(font_height) / 34.0)
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
    )
    padding = 4
    image = np.zeros(
        (
            max(1, text_height + baseline + padding * 2),
            max(1, text_width + padding * 2),
        ),
        dtype=np.uint8,
    )
    cv2.putText(
        image, text, (padding, padding + text_height),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, 255, 1, cv2.LINE_AA,
    )
    return _crop_nonzero(image)


def _crop_nonzero(mask: np.ndarray) -> np.ndarray:
    rows, columns = np.nonzero(mask)
    if rows.size == 0:
        return np.ones((1, 1), dtype=np.uint8) * 255
    return mask[rows.min():rows.max() + 1, columns.min():columns.max() + 1].copy()


def _paint_centered_mask(
    canvas: np.ndarray,
    rectangle: tuple[int, int, int, int],
    mask: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    """Center measured glyph ink in both axes, scaling down only when necessary."""
    x1, top, x2, bottom = rectangle
    available_width = max(1, x2 - x1 - 8)
    available_height = max(1, bottom - top - 8)
    scale = min(
        1.0,
        available_width / max(1, mask.shape[1]),
        available_height / max(1, mask.shape[0]),
    )
    if scale < 1.0:
        mask = cv2.resize(
            mask,
            (
                max(1, int(round(mask.shape[1] * scale))),
                max(1, int(round(mask.shape[0] * scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )
    left = x1 + (x2 - x1 - mask.shape[1]) // 2
    y = top + (bottom - top - mask.shape[0]) // 2
    # The requested rectangle may extend beyond the recorded frame, for
    # example when a completion card is rendered in a 100x160 test image.
    # Clip both destination and source to the *same* visible ink rectangle.
    # Empty intersections must be a no-op, not a zero-height broadcast.
    frame_height, frame_width = canvas.shape[:2]
    dst_x1 = max(0, left)
    dst_y1 = max(0, y)
    dst_x2 = min(frame_width, left + mask.shape[1])
    dst_y2 = min(frame_height, y + mask.shape[0])
    if dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
        return
    src_x1 = dst_x1 - left
    src_y1 = dst_y1 - y
    src_x2 = src_x1 + (dst_x2 - dst_x1)
    src_y2 = src_y1 + (dst_y2 - dst_y1)
    region = canvas[dst_y1:dst_y2, dst_x1:dst_x2]
    alpha = mask[src_y1:src_y2, src_x1:src_x2].astype(np.uint16)[..., None]
    foreground = np.asarray(color, dtype=np.uint16).reshape(1, 1, 3)
    blended = (
        region.astype(np.uint16) * (255 - alpha) + foreground * alpha + 127
    ) // 255
    region[:] = blended.astype(np.uint8)


def compose_display_frame(
    frame: np.ndarray,
    window_width: int,
    window_height: int,
    control_bar_height: int = CONTROL_BAR_HEIGHT,
    status_text: str = "",
    status_success: bool = True,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Fit a 4:3 video above a display-only control bar and return hit boxes."""
    width, height = max(1, int(window_width)), max(1, int(window_height))
    bar_height = min(max(36, int(control_bar_height)), max(36, height // 3))
    if height <= bar_height:
        bar_height = max(1, height // 3)
    video_height = max(1, height - bar_height)
    video = fit_frame_to_window(frame, width, video_height)
    canvas = np.zeros((height, width, frame.shape[2]), dtype=frame.dtype)
    canvas[:video_height] = video
    canvas[video_height:] = (36, 36, 36)
    cv2.line(canvas, (0, video_height), (width - 1, video_height), (90, 90, 90), 1)

    margin = max(6, min(16, width // 30))
    gap = max(6, min(14, width // 50))
    button_height = max(28, bar_height - 12)
    button_width = max(90, min(170, (width - margin * 2 - gap) // 3))
    y1 = video_height + max(4, (bar_height - button_height) // 2)
    y2 = min(height - 4, y1 + button_height)
    rectangles = {
        ACTION_VIEW_LOG: (margin, y1, margin + button_width, y2),
        ACTION_COPY_LOG: (
            margin + button_width + gap,
            y1,
            margin + button_width * 2 + gap,
            y2,
        ),
    }
    # The ROBOT VIEW tab is part of the recorded 640x480 image.  Convert its
    # source rectangle through the same letterbox geometry so mouse clicks are
    # correct in normal, resized, and fullscreen windows.
    from .costmap_minimap import robot_view_tab_rectangle
    _, offset_x, offset_y, fitted_width, fitted_height = _fit_frame_geometry(
        frame.shape[1], frame.shape[0], width, video_height
    )
    source_tab = robot_view_tab_rectangle(frame.shape[1], frame.shape[0])
    scale_x = fitted_width / frame.shape[1]
    scale_y = fitted_height / frame.shape[0]
    rectangles[ACTION_TOGGLE_ROBOT_VIEW] = (
        offset_x + int(round(source_tab[0] * scale_x)),
        offset_y + int(round(source_tab[1] * scale_y)),
        offset_x + int(round(source_tab[2] * scale_x)),
        offset_y + int(round(source_tab[3] * scale_y)),
    )
    labels = {
        ACTION_VIEW_LOG: ("LOG VIEW", "LOG VIEW"),
        ACTION_COPY_LOG: ("LOG COPY", "LOG COPY"),
    }
    for action, (x1, top, x2, bottom) in rectangles.items():
        if action == ACTION_TOGGLE_ROBOT_VIEW:
            continue
        cv2.rectangle(canvas, (x1, top), (x2, bottom), (76, 76, 76), -1)
        cv2.rectangle(canvas, (x1, top), (x2, bottom), (150, 150, 150), 1)
        _draw_button_label(canvas, (x1, top, x2, bottom), *labels[action])
    if status_text:
        status_x = rectangles[ACTION_COPY_LOG][2] + gap + 4
        available = width - status_x - margin
        if available >= 70:
            max_letters = max(8, available // 8)
            text = status_text[:max_letters]
            color = (90, 230, 90) if status_success else (80, 170, 255)
            cv2.putText(
                canvas, text, (status_x, y1 + button_height // 2 + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA,
            )
    return canvas, rectangles


class DisplayWindow:
    """Own HighGUI state and degrade safely when optional backend APIs fail."""

    def __init__(
        self,
        normal_width: int = 960,
        normal_height: int = 720,
        cv_module: Any = cv2,
        clock=time.monotonic,
    ) -> None:
        if normal_width < 1 or normal_height < 1:
            raise ValueError("display dimensions must be positive")
        self.cv = cv_module
        self._owner_thread_id = threading.get_ident()
        self.normal_size = (int(normal_width), int(normal_height))
        self.fullscreen = False
        self.closed = False
        self._clock = clock
        self._button_rectangles: dict[str, tuple[int, int, int, int]] = {}
        self._pending_actions: list[str] = []
        self._status_text = ""
        self._status_success = True
        self._status_until = 0.0
        self._normal_resize_attempts = 0
        # The frame is already resized and letterboxed by compose_display_frame().
        # Qt must fill its complete image viewport, otherwise KEEPRATIO applies a
        # second letterbox and the expanded GUI adds a toolbar around that result.
        flags = (
            getattr(self.cv, "WINDOW_NORMAL", 0)
            | getattr(self.cv, "WINDOW_FREERATIO", 0)
            | getattr(self.cv, "WINDOW_GUI_NORMAL", 0)
        )
        self.cv.namedWindow(WINDOW_NAME, flags)
        self.cv.resizeWindow(WINDOW_NAME, *self.normal_size)
        set_mouse_callback = getattr(self.cv, "setMouseCallback", None)
        if set_mouse_callback is not None:
            set_mouse_callback(WINDOW_NAME, self._on_mouse)

    def _require_owner_thread(self) -> None:
        if threading.get_ident() != self._owner_thread_id:
            raise RuntimeError("OpenCV HighGUI must run on its owner thread")

    def _on_mouse(self, event, x, y, flags=None, param=None) -> None:
        if event != getattr(self.cv, "EVENT_LBUTTONUP", 4):
            return
        for action, (x1, y1, x2, y2) in self._button_rectangles.items():
            if x1 <= int(x) <= x2 and y1 <= int(y) <= y2:
                self._pending_actions.append(action)
                return

    def consume_actions(self) -> list[str]:
        self._require_owner_thread()
        actions = self._pending_actions
        self._pending_actions = []
        return actions

    def set_status(self, text: str, success: bool, duration_sec: float = 3.0) -> None:
        self._require_owner_thread()
        self._status_text = str(text)
        self._status_success = bool(success)
        self._status_until = self._clock() + max(0.1, float(duration_sec))

    def _image_rect_size(self) -> tuple[int, int]:
        get_rect = getattr(self.cv, "getWindowImageRect", None)
        if get_rect is None:
            return self.normal_size
        try:
            _, _, width, height = get_rect(WINDOW_NAME)
        except (AttributeError, RuntimeError, cv2.error):
            return self.normal_size
        if width < 1 or height < 1:
            return self.normal_size
        return int(width), int(height)

    def toggle_fullscreen(self) -> bool:
        self._require_owner_thread()
        target = not self.fullscreen
        try:
            value = (
                getattr(self.cv, "WINDOW_FULLSCREEN", 1)
                if target
                else getattr(self.cv, "WINDOW_NORMAL", 0)
            )
            self.cv.setWindowProperty(
                WINDOW_NAME, getattr(self.cv, "WND_PROP_FULLSCREEN", 0), value
            )
            if not target:
                # Qt applies the fullscreen transition asynchronously. Retrying
                # from subsequent frames avoids a resize request being discarded.
                self._normal_resize_attempts = 3
            else:
                self._normal_resize_attempts = 0
        except (AttributeError, RuntimeError, cv2.error):
            return False
        self.fullscreen = target
        return True

    def show_and_poll(self, frame: np.ndarray) -> int:
        self._require_owner_thread()
        get_window_property = getattr(self.cv, "getWindowProperty", None)
        visible_property = getattr(self.cv, "WND_PROP_VISIBLE", None)
        if get_window_property is not None and visible_property is not None:
            try:
                visible = float(get_window_property(
                    WINDOW_NAME, visible_property
                ))
            except (AttributeError, RuntimeError, cv2.error):
                visible = 1.0
            if visible < 1.0:
                raise DisplayWindowClosed("AR Path Viewer window was closed")
        if self._normal_resize_attempts > 0:
            try:
                self.cv.resizeWindow(WINDOW_NAME, *self.normal_size)
            except (AttributeError, RuntimeError, cv2.error):
                self._normal_resize_attempts = 0
            else:
                self._normal_resize_attempts -= 1
        width, height = self._image_rect_size()
        if self._clock() >= self._status_until:
            self._status_text = ""
        display_frame, self._button_rectangles = compose_display_frame(
            frame,
            width,
            height,
            status_text=self._status_text,
            status_success=self._status_success,
        )
        self.cv.imshow(WINDOW_NAME, display_frame)
        wait_key = getattr(self.cv, "waitKeyEx", None)
        if wait_key is None:
            wait_key = self.cv.waitKey
        key_code = int(wait_key(1))
        if is_fullscreen_key(key_code):
            self.toggle_fullscreen()
            return -1
        return key_code

    def close(self) -> None:
        self._require_owner_thread()
        if self.closed:
            return
        self.closed = True
        try:
            self.cv.destroyWindow(WINDOW_NAME)
        except (AttributeError, RuntimeError, cv2.error):
            try:
                self.cv.destroyAllWindows()
            except (AttributeError, RuntimeError, cv2.error):
                pass
