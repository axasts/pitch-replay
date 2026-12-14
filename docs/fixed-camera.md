# Fixed panoramic camera

Some clubs record home matches with one fixed, stitched panoramic camera
that sees the whole pitch. Its lens/stitching bends straight lines (the near
touchline is visibly curved), so the broadcast workflow's single
homography per keyframe cannot map it accurately. The camera never moves,
though, so it only has to be calibrated **once** and the result reused for
every match recorded by the same, unmoved camera at the same resolution.

```sh
uv run --no-editable --extra extract pitch-replay calibrate-fixed HOME_MATCH.mp4 -o calib/home-camera.json --at 30
uv run --no-editable --extra extract pitch-replay extract HOME_MATCH.mp4 -o build/home --fixed-camera calib/home-camera.json --tile-size 960
uv run --no-editable pitch-replay view build/home
uv run --no-editable --extra extract pitch-replay render build/home -o build/home-side.mp4 --side-by-side
```

Use `--pitch-length` and `--pitch-width` on `calibrate-fixed` when the
pitch is not 105 × 68 m. Clicks are stored in pixels, so the dimensions can
be corrected later by re-running `calibrate-fixed` on the same file with the
new values. If they are unknown, `calibrate-fixed VIDEO -o FILE --estimate-size`
ranks likely sizes from how well the regulation-size areas and centre circle
agree with the corners and touchlines (a rough estimate). `--at` picks the frame shown (`[` / `]` move ±5 s,
useful when players hide a marking).

## Calibrating

1. **Landmarks.** Click each named landmark you can see: corners, halfway
   line ends, centre spot and circle, penalty and goal area corners, penalty
   spots. A yellow dot on the small pitch diagram shows the current target;
   `Tab` / `Shift+Tab` skip ones you cannot see. Six are the minimum; use as
   many as possible, spread over the whole pitch.
2. **Line points.** Press `L` and click extra points along the touchlines,
   goal lines and halfway line (`Tab` chooses which line). These only fix
   one coordinate each, but they let the fit follow the curvature between
   landmarks. Put several along the near touchline, where bending is worst.
3. **Auto-fit (`R`).** Snaps a few hundred extra points onto the painted
   lines and the centre circle, using a median of frames across the video so
   players disappear. Each point must be confirmed by a fit made without it.
   Press `R` again after fixing a landmark.
4. **Check.** After every click the projected pitch template (cyan) is
   redrawn. Save (`S`) when it lies on the painted lines everywhere. The
   status line shows the leave-one-out error: each named landmark predicted
   by a fit made without it.

`Backspace` undoes, `Delete` removes the current landmark, `Esc` saves and quits.
Re-running the command on an existing file resumes editing it.

## How it works

The fit is a homography plus a thin-plate-spline residual, from pixels to
pitch metres and back. Every frame is then **rectified**: remapped to the
closest single-homography view of the pitch, the same size as the source.
Rectification shears tall objects, so detection runs on the original frames,
where people stand upright, and each box is moved so its ground point (feet,
or centre for the ball) lands on the rectified pixel of the same pitch
position. Tracking, kit colours and annotations run in rectified pixels and
the pipeline uses one exact homography for every frame, so nothing
downstream changes. A fixed camera never cuts, so the whole window is one
usable segment (letterbox bars would otherwise fail the grass-share test). The calibration is copied into the output folder as
`fixed_camera.json`; side-by-side export uses it to show rectified footage
under the extracted boxes.

`--tile-size` runs the detector on overlapping tiles (25% overlap) of the
picture, skipping black letterbox bars, instead
of shrinking the whole wide frame to the model resolution, so distant
players stay large enough to detect. Boxes cut by an inner tile edge are
dropped in favour of the neighbouring tile's full view, and duplicates are
merged. It costs one detector pass per tile.

## Limits

The warp is only as good as the clicks; check the overlay. Points beyond
the clicked area are extrapolated smoothly but untrusted. If the camera is
bumped, re-zoomed, or the recording resolution changes, recalibrate (a
size mismatch is refused). Players' bodies are remapped with the ground, so
they may lean slightly in the rectified view; positions use the foot point.
