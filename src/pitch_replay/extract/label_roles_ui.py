"""Click one or more example torsos per role at the start of a match."""

import os
from pathlib import Path
import numpy as np
from .calibrate_ui import ImageViewport
from .role_examples import (
    ROLE_KEYS,
    RoleExample,
    RoleExamples,
    load_role_examples,
    sample_torso,
    save_role_examples,
)

LABELS = {
    "home": "home player",
    "home_goalkeeper": "home goalkeeper",
    "away": "away player",
    "away_goalkeeper": "away goalkeeper",
    "referee": "referee",
    "linesman": "linesman",
}
COLOURS = {
    "home": (230, 70, 70),
    "home_goalkeeper": (255, 170, 60),
    "away": (70, 160, 255),
    "away_goalkeeper": (120, 230, 255),
    "referee": (40, 40, 40),
    "linesman": (200, 200, 200),
}


class RoleLabelSession:
    def __init__(self, examples: RoleExamples):
        self.examples = examples
        self.index = 0
        self.message = "press 1-6 to choose a role, then click a torso"

    @property
    def role(self) -> str:
        return ROLE_KEYS[self.index]

    def choose(self, index: int) -> None:
        if 0 <= index < len(ROLE_KEYS):
            self.index = index

    def add(self, image, frame: int, x: float, y: float) -> bool:
        lab = sample_torso(image, x, y)
        if lab is None:
            self.message = "no kit colour there (grass?): click the shirt"
            return False
        self.examples.examples.append(RoleExample(self.role, lab, frame, (x, y)))
        self.message = f"added {LABELS[self.role]}"
        return True

    def undo(self) -> None:
        if self.examples.examples:
            self.examples.examples.pop()

    def missing(self) -> list[str]:
        have = {e.role for e in self.examples.examples}
        return [LABELS[r] for r in ("home", "away", "referee") if r not in have]


def run_label_roles(reader, out: Path, at_s: float = 0.0, max_frames: int | None = None) -> None:
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import cv2
    import pygame

    info, out = reader.info, Path(out)
    session = RoleLabelSession(load_role_examples(out) if out.exists() else RoleExamples())
    frame = min(info.n_frames - 1, max(0, round(at_s * info.fps)))
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode((1360, 820), pygame.RESIZABLE)
        pygame.display.set_caption("pitch-replay: label kit colours")
        font = pygame.font.Font(None, 22)
        clock = pygame.time.Clock()
        view = ImageViewport((info.width, info.height), (10, 60, 1340, 700))
        shown, image, surface, drawn, running = None, None, None, 0, True
        while running and (max_frames is None or drawn < max_frames):
            sw, sh = screen.get_size()
            view.rect = (10, 60, sw - 20, sh - 100)
            if shown != frame:
                image = reader.read(frame)
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                surface = pygame.image.frombuffer(rgb.tobytes(), (info.width, info.height), "RGB")
                shown = frame
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    screen = pygame.display.set_mode((max(800, event.w), max(600, event.h)), pygame.RESIZABLE)
                elif event.type == pygame.KEYDOWN:
                    if pygame.K_1 <= event.key <= pygame.K_6:
                        session.choose(event.key - pygame.K_1)
                    elif event.key == pygame.K_BACKSPACE:
                        session.undo()
                    elif event.key == pygame.K_LEFTBRACKET:
                        frame = max(0, frame - round(5 * info.fps))
                    elif event.key == pygame.K_RIGHTBRACKET:
                        frame = min(info.n_frames - 1, frame + round(5 * info.fps))
                    elif event.key in (pygame.K_s, pygame.K_ESCAPE):
                        save_role_examples(session.examples, out)
                        missing = session.missing()
                        session.message = f"saved {out}" + (f"; still missing: {', '.join(missing)}" if missing else "")
                        if event.key == pygame.K_ESCAPE:
                            running = False
                elif event.type == pygame.MOUSEWHEEL:
                    view.zoom_at(pygame.mouse.get_pos(), 1.25**event.y)
                elif event.type == pygame.MOUSEMOTION and getattr(event, "buttons", (0, 0, 0))[1]:
                    view.pan(*event.rel)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    point = view.to_image(event.pos)
                    if point is not None:
                        session.add(image, frame, *point)
            screen.fill((18, 22, 28))
            scale = view.scale
            size = (round(info.width * scale), round(info.height * scale))
            screen.set_clip(view.rect)
            screen.blit(
                pygame.transform.smoothscale(surface, size) if scale < 1 else pygame.transform.scale(surface, size),
                view.to_screen((0, 0)),
            )
            for e in session.examples.examples:
                if e.frame == frame:
                    pygame.draw.circle(screen, COLOURS[e.role], view.to_screen(e.pixel), 7, 3)
            screen.set_clip(None)
            keys = "   ".join(f"{i + 1} {LABELS[r]}" for i, r in enumerate(ROLE_KEYS))
            lines = [
                f"ROLE: {LABELS[session.role]} — click the shirt   ({len(session.examples.examples)} examples) — {session.message}",
                keys,
            ]
            for i, text in enumerate(lines):
                screen.blit(font.render(text, True, (230, 230, 230)), (12, 8 + 22 * i))
            screen.blit(
                font.render("Label 2-3 examples per team in different areas (sun/shade).  Backspace undo   [ ] -/+5 s   wheel zoom   S save   Esc save+quit", True, (180, 180, 180)),
                (12, sh - 30),
            )
            pygame.display.flip()
            drawn += 1
            clock.tick(30)
    finally:
        pygame.display.quit()
