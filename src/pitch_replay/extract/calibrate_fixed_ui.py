"""One-off click calibration for a fixed (panoramic) camera.

Click named landmarks, then extra points along the touchlines, goal lines
and halfway line so the fit can follow their curvature. The projected pitch
template is redrawn after every click: when it sits on the painted lines
everywhere, save. The result is reused for every match from that camera.
"""

import os
from pathlib import Path
import numpy as np
from .calibrate_ui import ImageViewport, canonical_landmarks, template_lines
from .fixed_camera import (
    LINE_NAMES,
    FixedCameraCalibration,
    fit_fixed_camera,
    line_constraint,
    load_fixed_calibration,
    refine_with_lines,
    save_fixed_calibration,
)
from .homography import CalibrationError
from .pitch_model import landmarks


class FixedCalibrationSession:
    """Editing state, kept free of pygame so it can be tested headless."""

    def __init__(self, calibration: FixedCameraCalibration):
        self.calibration = calibration
        table = landmarks(calibration.pitch_length, calibration.pitch_width)
        self.table = table
        self.names = canonical_landmarks(table)
        self.line_mode = False
        self.landmark_index = 0
        self.line_index = 0
        self.history: list[tuple] = []
        self.model = None
        self.message = ""
        self.refit()

    @property
    def target(self) -> str:
        return (
            LINE_NAMES[self.line_index]
            if self.line_mode
            else self.names[self.landmark_index]
        )

    def cycle(self, step: int = 1) -> None:
        if self.line_mode:
            self.line_index = (self.line_index + step) % len(LINE_NAMES)
        else:
            self.landmark_index = (self.landmark_index + step) % len(self.names)

    def toggle_mode(self) -> None:
        self.line_mode = not self.line_mode

    def place(self, x: float, y: float) -> None:
        c = self.calibration
        if self.line_mode:
            c.line_points.append((self.target, float(x), float(y)))
            self.history.append(("line",))
        else:
            name = self.target
            self.history.append(("point", name, c.points.get(name)))
            c.points[name] = (float(x), float(y))
            # Advance to the next landmark not yet placed.
            for _ in range(len(self.names)):
                self.cycle()
                if self.target not in c.points:
                    break
        self.refit()

    def remove_current(self) -> None:
        if not self.line_mode and self.target in self.calibration.points:
            self.history.append(
                ("point", self.target, self.calibration.points.pop(self.target))
            )
            self.refit()

    def undo(self) -> None:
        if not self.history:
            return
        entry = self.history.pop()
        if entry[0] == "lines":
            self.calibration.line_points = entry[1]
        elif entry[0] == "line":
            self.calibration.line_points.pop()
        else:
            _, name, previous = entry
            if previous is None:
                self.calibration.points.pop(name, None)
            else:
                self.calibration.points[name] = previous
        self.refit()

    def auto_refine(self, background) -> None:
        """Snap automatic points onto the painted lines of a player-free image."""
        try:
            refined, residual = refine_with_lines(self.calibration, background)
        except (CalibrationError, np.linalg.LinAlgError, ValueError) as exc:
            self.message = f"auto-fit failed: {exc}"
            return
        self.history.append(("lines", list(self.calibration.line_points)))
        self.calibration.line_points = refined.line_points
        self.refit()
        auto = sum(p[0].startswith("auto:") for p in refined.line_points)
        self.message += f"; {auto} line points fitted ({residual:.2f} m)"

    def refit(self) -> None:
        try:
            self.model = fit_fixed_camera(self.calibration, grid_step=32)
            self.message = f"leave-one-out error {self.model.error_m:.2f} m"
        except (CalibrationError, np.linalg.LinAlgError, ValueError) as exc:
            self.model = None
            self.message = str(exc)

    def template_pixels(self, samples: int = 60) -> list[np.ndarray]:
        """Pitch template lines in source pixels under the current fit."""
        if self.model is None:
            return []
        c = self.calibration
        out = []
        for line in template_lines(c.pitch_length, c.pitch_width):
            line = np.asarray(line, float)
            # Densify straight segments so curvature shows.
            dense = [
                a + (b - a) * t
                for a, b in zip(line[:-1], line[1:])
                for t in np.linspace(0, 1, max(2, samples // len(line)), endpoint=False)
            ] + [line[-1]]
            out.append(self.model.pitch_to_image(np.array(dense)))
        return out


def median_background(reader, samples: int = 15):
    """Per-pixel median of frames spread over the video: players vanish."""
    n = reader.info.n_frames
    frames = [reader.read(int(f)) for f in np.linspace(0, n - 1, min(samples, n))]
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def run_calibrate_fixed(
    reader,
    out: Path,
    pitch_length: float | None = None,
    pitch_width: float | None = None,
    at_s: float = 0.0,
    max_frames: int | None = None,
) -> None:
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import cv2
    import pygame

    info = reader.info
    out = Path(out)
    if out.exists():
        calibration = load_fixed_calibration(out)
        if (calibration.image_width, calibration.image_height) != (
            info.width,
            info.height,
        ):
            raise ValueError("existing calibration is for a different video size")
        # Clicks are pixels, so exact dimensions can be supplied later.
        if pitch_length is not None:
            calibration.pitch_length = float(pitch_length)
        if pitch_width is not None:
            calibration.pitch_width = float(pitch_width)
    else:
        calibration = FixedCameraCalibration(
            info.width,
            info.height,
            105.0 if pitch_length is None else float(pitch_length),
            68.0 if pitch_width is None else float(pitch_width),
            video=str(info.path),
        )
    frame = min(info.n_frames - 1, max(0, round(at_s * info.fps)))
    session = FixedCalibrationSession(calibration)
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode((1360, 820), pygame.RESIZABLE)
        pygame.display.set_caption(
            "pitch-replay fixed-camera calibration — far/top is negative y"
        )
        font = pygame.font.Font(None, 22)
        clock = pygame.time.Clock()
        view = ImageViewport((info.width, info.height), (10, 60, 1340, 640))
        surface, shown, drawn, running = None, None, 0, True
        background = None
        while running and (max_frames is None or drawn < max_frames):
            sw, sh = screen.get_size()
            view.rect = (10, 60, sw - 20, sh - 200)
            if shown != frame:
                image = cv2.cvtColor(reader.read(frame), cv2.COLOR_BGR2RGB)
                surface = pygame.image.frombuffer(
                    image.tobytes(), (info.width, info.height), "RGB"
                )
                shown = frame
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    screen = pygame.display.set_mode(
                        (max(800, event.w), max(600, event.h)), pygame.RESIZABLE
                    )
                elif event.type == pygame.KEYDOWN:
                    shift = getattr(event, "mod", 0) & pygame.KMOD_SHIFT
                    if event.key in (pygame.K_s, pygame.K_ESCAPE):
                        calibration.frame = int(reader.first + frame)
                        save_fixed_calibration(calibration, out)
                        session.message = f"saved {out}"
                        if event.key == pygame.K_ESCAPE:
                            running = False
                    elif event.key == pygame.K_TAB:
                        session.cycle(-1 if shift else 1)
                    elif event.key == pygame.K_r:
                        if background is None:
                            background = median_background(reader)
                        session.auto_refine(background)
                    elif event.key == pygame.K_l:
                        session.toggle_mode()
                    elif event.key == pygame.K_BACKSPACE:
                        session.undo()
                    elif event.key == pygame.K_DELETE:
                        session.remove_current()
                    elif event.key == pygame.K_LEFTBRACKET:
                        frame = max(0, frame - round(5 * info.fps))
                    elif event.key == pygame.K_RIGHTBRACKET:
                        frame = min(info.n_frames - 1, frame + round(5 * info.fps))
                elif event.type == pygame.MOUSEWHEEL:
                    view.zoom_at(pygame.mouse.get_pos(), 1.25**event.y)
                elif (
                    event.type == pygame.MOUSEMOTION
                    and getattr(event, "buttons", (0, 0, 0))[1]
                ):
                    view.pan(*event.rel)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    point = view.to_image(event.pos)
                    if point is not None:
                        session.place(*point)

            screen.fill((18, 22, 28))
            x, y, w, h = view.rect
            scale = view.scale
            size = (round(info.width * scale), round(info.height * scale))
            origin = view.to_screen((0, 0))
            screen.set_clip(view.rect)
            screen.blit(
                pygame.transform.smoothscale(surface, size)
                if scale < 1
                else pygame.transform.scale(surface, size),
                origin,
            )
            for line in session.template_pixels():
                pts = [tuple(view.to_screen(p)) for p in line if np.isfinite(p).all()]
                if len(pts) > 1:
                    pygame.draw.lines(screen, (0, 230, 255), False, pts, 1)
            for name, p in calibration.points.items():
                sp = view.to_screen(p)
                colour = (255, 220, 0) if name == session.target else (255, 80, 200)
                pygame.draw.circle(screen, colour, sp, 5, 2)
                screen.blit(font.render(name, True, colour), sp + [6, -18])
            for name, px, py in calibration.line_points:
                pygame.draw.circle(screen, (120, 255, 120), view.to_screen((px, py)), 3)
            screen.set_clip(None)
            mode = "LINE" if session.line_mode else "LANDMARK"
            texts = [
                f"{mode}: click  {session.target}",
                f"{len(calibration.points)} landmarks, {len(calibration.line_points)} line points — "
                + session.message,
                "Tab/Shift+Tab next/prev target   L landmarks/lines   R auto-fit to painted lines   Backspace undo   "
                "Delete remove landmark   [ ] -/+5 s   wheel zoom, middle-drag pan   S save   Esc save+quit",
            ]
            for i, text in enumerate(texts):
                position = (12, 8 + 22 * i) if i < 2 else (12, sh - 30)
                screen.blit(font.render(text, True, (230, 230, 230)), position)
            # Pitch diagram with the current target highlighted.
            c = calibration
            ds = min(1.2, (sw - 40) / 4 / c.pitch_length)
            centre = np.array([sw / 2, sh - 100])
            for line in template_lines(c.pitch_length, c.pitch_width):
                pts = [tuple(centre + np.asarray(p) * ds) for p in line]
                pygame.draw.lines(screen, (90, 110, 120), False, pts, 1)
            if session.line_mode and session.target == "centre_circle":
                pygame.draw.circle(screen, (255, 220, 0), centre, 9.15 * ds, 3)
            elif session.line_mode:
                axis, value = line_constraint(session.target, c.pitch_length, c.pitch_width)
                ends = np.array([[-c.pitch_length / 2, -c.pitch_width / 2], [c.pitch_length / 2, c.pitch_width / 2]])
                ends[:, axis] = value
                pygame.draw.line(
                    screen, (255, 220, 0), centre + ends[0] * ds, centre + ends[1] * ds, 3
                )
            else:
                tp = centre + np.asarray(session.table[session.target]) * ds
                pygame.draw.circle(screen, (255, 220, 0), tp, 5)
            pygame.display.flip()
            drawn += 1
            clock.tick(30)
    finally:
        pygame.display.quit()
