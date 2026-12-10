"""Showcase grid of policy videos: one tile per trained policy, in the order the variants were made.

Reads the tile list from scripts/dev/video_grid_tiles.yaml (label, kind, outcome, path and an
optional gait_start, row-major, 4 tiles per row) and writes into --out
(default outputs/showcase/policy_grid/):

  course.gif, course.mp4  how far each policy gets on its course. All tiles first go down to the
                          lowest source frame rate among the tiles (low_fps). T is the shortest
                          source duration (or --course-seconds); each tile keeps its first
                          min(duration, --max-speedup x T) seconds (default 3T) and is sped up by
                          kept / T (1x to 3x), so every tile lasts T. A tile shorter than an
                          overridden T holds its last frame. The MP4 runs at low_fps.
  gait.gif, gait.mp4      each tile plays a real-time --gait-seconds (10 s) window starting at the
                          tile's gait_start (default 5 s), to compare how the gaits look.
  tiles.txt               order, labels, source paths, low_fps, T, kept seconds, speed factors
                          and gait windows.

Every tile is scaled and letterboxed to --tile-size (default 320x180) and carries a 2-line caption
in a dark box at the top: the label, then "kind · outcome" (in the course grid also the speed
factor and the crop, e.g. "gauntlet 0.8 · timeout · x2.0 · first 55 of 208 s"). A tile whose video is missing or unreadable (for example an mp4 still being
written, with no moov atom yet) is a dark tile with its label and "no video yet".

The MP4s are H.264 (yuv420p) at the full tile size (gait at 25 fps, course at low_fps). The GIFs are 10 fps with a
generated palette (palettegen stats_mode=diff); when a GIF comes out above --gif-max-mb (40 MB),
it is rewritten with smaller tiles, then a lower frame rate, until it fits.

CPU only: uses the ffmpeg binary of imageio-ffmpeg, every call under nice -n 19 with -threads 4.
Per-tile clips go to a temporary directory that is deleted at the end. Rerun from anywhere (the
repo root is found from this file's location); a rerun picks up videos that did not exist before,
such as the R2b gauntlets rendered by the overnight queue:

    python scripts/dev/video_grid.py
    python scripts/dev/video_grid.py --tile-size 256x144 --gif-fps 8
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import yaml

try:
    from PIL import ImageFont  # only to shrink a caption line that would not fit the tile
except ImportError:
    ImageFont = None

REPO = Path(__file__).resolve().parents[2]
DEFAULT_TILES = REPO / "scripts" / "dev" / "video_grid_tiles.yaml"
DEFAULT_OUT = REPO / "outputs" / "showcase" / "policy_grid"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
COLS = 4
MP4_FPS = 25
DEFAULT_GAIT_START = 5.0
DARK = "0x1c1c1c"
CLIP_TIMEOUT_S = 1800
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


@dataclass
class Tile:
    index: int
    label: str
    kind: str
    outcome: str
    path: Path
    gait_start: float
    duration: float | None = None  # None: missing or unreadable
    fps: float | None = None  # source frame rate
    problem: str = ""  # why there is no video, for tiles.txt


def _font(bold: bool) -> Path | None:
    names = (["DejaVuSans-Bold.ttf", "DejaVuSansMono-Bold.ttf"] if bold else []) + [
        "DejaVuSans.ttf", "DejaVuSansMono.ttf"]
    return next((FONT_DIR / n for n in names if (FONT_DIR / n).is_file()), None)


def _size(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)x(\d+)", text)
    if not m or int(m.group(1)) < 2 or int(m.group(2)) < 2:
        raise argparse.ArgumentTypeError(f"expected WxH, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def _even_size(text: str) -> tuple[int, int]:
    w, h = _size(text)
    if w % 2 or h % 2:
        raise argparse.ArgumentTypeError(f"tile size must be even (yuv420p), got {text!r}")
    return w, h


def _filter_path(path: Path) -> str:
    """Escape a file path for a filter option value: option level, then filtergraph level."""
    s = str(path)
    for ch in "\\':":
        s = s.replace(ch, "\\" + ch)
    for ch in "\\'[],;":
        s = s.replace(ch, "\\" + ch)
    return s


def _ffmpeg(args: list[str], timeout: float = CLIP_TIMEOUT_S) -> tuple[bool, str]:
    """Run ffmpeg under nice -n 19. A hang or a crash without an error message is retried once."""
    cmd = ["nice", "-n", "19", FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
           *args]
    err = ""
    for attempt in range(2):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            err = f"timed out after {timeout:.0f} s"
            continue
        if r.returncode == 0:
            return True, ""
        err = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else f"exit {r.returncode}"
        if r.stderr.strip():
            break
    return False, err


def _probe(path: Path) -> tuple[float | None, float | None, str]:
    """Duration (s) and frame rate from `ffmpeg -i`, or None, None and the reason."""
    if not path.is_file():
        return None, None, "missing"
    cmd = ["nice", "-n", "19", FFMPEG, "-hide_banner", "-nostdin", "-i", str(path)]
    out = ""
    for _ in range(2):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stderr
            break
        except subprocess.TimeoutExpired:
            out = "probe timed out"
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", out)
    video = re.search(r"Stream #\S+.*: Video:.*", out)
    if not m or not video:
        lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
        return None, None, "unreadable: " + (lines[-1] if lines else "no output")
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    f = re.search(r"([\d.]+) fps", video.group(0))
    fps = float(f.group(1)) if f and float(f.group(1)) > 0 else None
    return (dur, fps, "") if dur > 0 else (None, None, "unreadable: zero duration")


def _outcome_from_course(video: Path) -> str:
    """robot_status from the course's results.csv (or summary.txt) for this run, seed and robot."""
    parts = video.parts
    if "recordings" not in parts:
        return ""
    i = parts.index("recordings")
    course_dir = Path(*parts[:i])
    run = parts[i + 1] if i + 1 < len(parts) - 1 else None
    seed = next((p[4:] for p in parts[i + 1:] if re.fullmatch(r"seed\d+", p)), None)
    m = re.search(r"video_robot(\d+)", video.name)
    robot = m.group(1) if m else None
    results = course_dir / "results.csv"
    if results.is_file():
        try:
            with results.open(newline="") as f:
                rows = list(csv.DictReader(f))
        except (OSError, csv.Error):
            rows = []
        status = {r.get("robot_status") or "" for r in rows
                  if (run is None or r.get("run") == run)
                  and (seed is None or r.get("seed") == seed)
                  and (robot is None or r.get("robot") == robot)}
        status.discard("")
        if len(status) == 1:
            return status.pop().replace("_", " ")
    summary = course_dir / "summary.txt"
    if summary.is_file() and run:
        text = summary.read_text(errors="replace")
        block = text.split(f"Run: {run}\n", 1)
        if len(block) == 2:
            m = re.search(r"(\d+) attempts?; finished (\d+);.*?falls (\d+)", block[1])
            if m and int(m.group(1)) == 1:
                if int(m.group(2)) == 1:
                    return "finished"
                return "fell" if int(m.group(3)) > 0 else "not finished"
    return ""


def load_tiles(path: Path) -> list[Tile]:
    entries = (yaml.safe_load(path.read_text()) or {}).get("tiles") or []
    tiles = []
    for i, e in enumerate(entries):
        video = Path(str(e.get("path", "")))
        video = video if video.is_absolute() else REPO / video
        outcome = str(e.get("outcome") or "").strip() or _outcome_from_course(video)
        tiles.append(Tile(index=i + 1, label=str(e.get("label", f"tile {i + 1}")),
                          kind=str(e.get("kind") or ""), outcome=outcome, path=video,
                          gait_start=float(e.get("gait_start", DEFAULT_GAIT_START))))
    return tiles


@dataclass
class CoursePlan:
    low_fps: float  # lowest source frame rate among the tiles with a video
    seconds: float  # T: length of every tile
    max_speedup: float

    def kept(self, tile: Tile) -> float | None:
        """Seconds kept from the start of the tile's video."""
        if tile.duration is None:
            return None
        return min(tile.duration, self.max_speedup * self.seconds)

    def factor(self, tile: Tile) -> float | None:
        kept = self.kept(tile)
        return None if kept is None else max(1.0, kept / self.seconds)

    def cropped(self, tile: Tile) -> bool:
        kept = self.kept(tile)
        return kept is not None and kept < tile.duration - 0.05


def course_plan(tiles: list[Tile], args) -> CoursePlan:
    present = [t for t in tiles if t.duration is not None]
    rates = [t.fps for t in present if t.fps]
    low_fps = min(rates) if rates else float(MP4_FPS)
    if args.course_seconds:
        seconds = args.course_seconds
    else:
        seconds = min((t.duration for t in present), default=10.0)
    return CoursePlan(low_fps=low_fps, seconds=seconds, max_speedup=args.max_speedup)


def gait_window(tile: Tile, seconds: float) -> tuple[float, float] | None:
    if tile.duration is None:
        return None
    start = max(0.0, min(tile.gait_start, tile.duration - seconds))
    return start, min(tile.duration, start + seconds)


def _letterbox(w: int, h: int) -> str:
    return (f"scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1")


def make_clip(tile: Tile, mode: str, plan: CoursePlan, gait_seconds: float,
              size: tuple[int, int], out: Path) -> bool:
    """Per-tile clip, letterboxed, no caption: course at plan.low_fps and plan.seconds long, gait
    at MP4_FPS and gait_seconds long. Without a usable video it is a dark clip (returns False)."""
    w, h = size
    seconds, fps = (plan.seconds, plan.low_fps) if mode == "course" else (gait_seconds, MP4_FPS)
    enc = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p",
           "-threads", "4", str(out)]
    pad = f"tpad=stop_mode=clone:stop_duration={seconds}"
    if tile.duration is not None:
        if mode == "course":
            # frame rate down to low_fps, the first `kept` s (-t on the input), sped up by kept / T
            vf = (f"fps={fps:g},setpts=(PTS-STARTPTS)/{plan.factor(tile):.6f},fps={fps:g},"
                  f"{_letterbox(w, h)},{pad}")
            src = ["-threads", "4", "-t", f"{plan.kept(tile):.3f}", "-i", str(tile.path)]
        else:
            start, _ = gait_window(tile, seconds)
            vf = f"setpts=PTS-STARTPTS,fps={fps:g},{_letterbox(w, h)},{pad}"
            src = ["-threads", "4", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}",
                   "-i", str(tile.path)]
        ok, err = _ffmpeg([*src, "-vf", vf, "-t", f"{seconds:.3f}", *enc])
        if ok:
            return True
        tile.problem = f"failed to cut ({err})"
        print(f"  tile {tile.index} {tile.label}: {tile.problem}; using a dark tile", flush=True)
        tile.duration = None
    ok, err = _ffmpeg(["-f", "lavfi", "-i", f"color=c={DARK}:s={w}x{h}:r={fps:g}:d={seconds}",
                       *enc])
    if not ok:
        raise RuntimeError(f"cannot make a dark tile: {err}")
    return False


def _write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _fit(text: str, font: Path | None, fs: int, max_w: int, min_fs: int = 7) -> int:
    """Largest font size <= fs at which `text` is at most max_w px wide (measured with Pillow)."""
    if font is None or ImageFont is None:
        return fs
    while fs > min_fs and ImageFont.truetype(str(font), fs).getlength(text) > max_w:
        fs -= 1
    return fs


def _caption_filters(tile: Tile, mode: str, plan: CoursePlan, size: tuple[int, int],
                     tmp: Path) -> str:
    """drawbox + drawtext chain for one tile at output tile size `size`."""
    w, h = size
    fs1 = max(9, round(h * 0.068))
    fs2 = max(8, round(h * 0.06))
    pad = max(2, round(h * 0.017))
    y2 = pad + fs1 + pad
    box_h = max(y2 + fs2 + pad + 1, round(h * 0.22))  # also hides the sources' own overlay text
    items = [tile.kind, tile.outcome]
    if mode == "course" and tile.duration is not None:
        items.append(f"x{plan.factor(tile):.1f}")
        if plan.cropped(tile):
            items.append(f"first {plan.kept(tile):.0f} of {tile.duration:.0f} s")
    line2 = " · ".join(x for x in items if x)
    f1 = _write_text(tmp / f"label_{tile.index:02d}_1.txt", tile.label)
    f2 = _write_text(tmp / f"label_{tile.index:02d}_2.txt", line2)
    bold, regular = _font(True), _font(False)
    max_w = w - 2 * (pad + 2)

    def text(file: Path, font: Path | None, fs: int, color: str, x: str, y: str) -> str:
        fontopt = f"fontfile={_filter_path(font)}:" if font else ""
        return (f"drawtext={fontopt}textfile={_filter_path(file)}:expansion=none:fontsize={fs}:"
                f"fontcolor={color}:x={x}:y={y}:y_align=font")

    chain = [f"drawbox=x=0:y=0:w=iw:h={box_h}:color=black@0.8:t=fill",
             text(f1, bold, _fit(tile.label, bold, fs1, max_w), "white", str(pad + 2), str(pad)),
             text(f2, regular, _fit(line2, regular, fs2, max_w), "0xd8d8d8", str(pad + 2),
                  str(y2))]
    if tile.duration is None:
        f3 = _write_text(tmp / f"label_{tile.index:02d}_3.txt", "no video yet")
        chain.append(text(f3, regular, fs1, "0x9a9a9a", "(w-text_w)/2",
                          f"{box_h}+(h-{box_h}-{fs1})/2"))
    return ",".join(chain)


def _grid_graph(tiles: list[Tile], mode: str, plan: CoursePlan, clip_size: tuple[int, int],
                size: tuple[int, int], tmp: Path) -> str:
    """Filtergraph from the per-tile clip inputs to a stacked grid labelled [grid]."""
    w, h = size
    fps = plan.low_fps if mode == "course" else MP4_FPS
    rows = math.ceil(len(tiles) / COLS)
    parts, labels = [], []
    for i, tile in enumerate(tiles):
        scale = f"scale={w}:{h}:flags=area,setsar=1," if size != clip_size else ""
        parts.append(f"[{i}:v]{scale}{_caption_filters(tile, mode, plan, size, tmp)}[t{i}]")
        labels.append(f"[t{i}]")
    for j in range(len(tiles), rows * COLS):  # blank cells in an incomplete last row
        parts.append(f"color=c=black:s={w}x{h}:r={fps:g}[t{j}]")
        labels.append(f"[t{j}]")
    layout = "|".join(f"{(k % COLS) * w}_{(k // COLS) * h}" for k in range(rows * COLS))
    parts.append(f"{''.join(labels)}xstack=inputs={rows * COLS}:layout={layout}:shortest=1[grid]")
    return ";".join(parts)


def write_mp4(clips: list[Path], graph: str, fps: float, out: Path) -> None:
    inputs = [a for c in clips for a in ("-i", str(c))]
    ok, err = _ffmpeg([*inputs, "-filter_complex", graph, "-map", "[grid]", "-an",
                       "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                       "-r", f"{fps:g}", "-movflags", "+faststart", "-threads", "4", str(out)])
    if not ok:
        raise RuntimeError(f"{out.name}: {err}")


def write_gif(clips: list[Path], graph: str, fps: int, out: Path, tmp: Path) -> None:
    inputs = [a for c in clips for a in ("-i", str(c))]
    palette = tmp / f"palette_{out.stem}.png"
    ok, err = _ffmpeg([*inputs, "-filter_complex",
                       f"{graph};[grid]fps={fps},palettegen=stats_mode=diff[p]", "-map", "[p]",
                       "-frames:v", "1", "-update", "1", "-threads", "4", str(palette)])
    if not ok:
        raise RuntimeError(f"{out.name} palette: {err}")
    ok, err = _ffmpeg([*inputs, "-i", str(palette), "-filter_complex",
                       f"{graph};[grid]fps={fps}[g];[g][{len(clips)}:v]paletteuse="
                       f"dither=bayer:bayer_scale=4:diff_mode=rectangle[out]",
                       "-map", "[out]", "-loop", "0", "-threads", "4", str(out)])
    palette.unlink(missing_ok=True)
    if not ok:
        raise RuntimeError(f"{out.name}: {err}")


def fit_gif(tiles: list[Tile], mode: str, plan: CoursePlan, clips: list[Path], args, out: Path,
            tmp: Path) -> tuple[tuple[int, int], int]:
    """Write the GIF; while it exceeds --gif-max-mb, shrink the tiles (to 240 px wide at least),
    then lower the frame rate (to 5 fps at least). Returns the tile size and fps used."""
    tw, th = args.tile_size
    gw, gh = args.gif_tile_size or args.tile_size
    fps = args.gif_fps
    for attempt in range(4):
        graph = _grid_graph(tiles, mode, plan, (tw, th), (gw, gh), tmp)
        write_gif(clips, graph, fps, out, tmp)
        mb = out.stat().st_size / 1e6
        print(f"  {out.name}: {mb:.1f} MB at {gw}x{gh} tiles, {fps} fps", flush=True)
        if mb <= args.gif_max_mb or attempt == 3:
            break
        before = (gw, gh, fps)
        r = args.gif_max_mb * 0.9 / mb
        s = max(math.sqrt(r), min(1.0, 240 / gw))
        if s < 0.98:
            nw = max(2, int(gw * s) // 2 * 2)
            nh = max(2, round(nw * th / tw))
            r /= (nw * nh) / (gw * gh)
            gw, gh = nw, nh
        if r < 0.98:
            fps = max(5, int(fps * r))
        if (gw, gh, fps) == before:
            break  # nothing left to cut
    if out.stat().st_size / 1e6 > args.gif_max_mb:
        print(f"  warning: {out.name} is still above {args.gif_max_mb} MB", flush=True)
    return (gw, gh), fps


def write_index(tiles: list[Tile], args, plan: CoursePlan, gif_settings: dict,
                out: Path) -> None:
    tw, th = args.tile_size
    t_from = "--course-seconds" if args.course_seconds else "shortest source"
    lines = [
        f"Policy video grid, written {time.strftime('%Y-%m-%d %H:%M')} by scripts/dev/video_grid.py"
        f" from {args.tiles.relative_to(REPO) if args.tiles.is_relative_to(REPO) else args.tiles}",
        f"Layout: {COLS} per row, row-major. MP4: {tw}x{th} tiles, H.264; course.mp4 at "
        f"{plan.low_fps:g} fps, gait.mp4 at {MP4_FPS} fps.",
        *(f"{name}.gif: {g[0][0]}x{g[0][1]} tiles, {g[1]} fps" for name, g in gif_settings.items()),
        f"course: low_fps = {plan.low_fps:g} fps (lowest source rate), T = {plan.seconds:.2f} s "
        f"({t_from}); each tile keeps its first min(duration, {plan.max_speedup:g} x T) s and is "
        "sped up by kept / T (at least 1x; a tile shorter than T holds its last frame)",
        f"gait: real-time {args.gait_seconds:g} s window from gait_start",
        "",
        f"{'#':>2}  {'label':<30} {'kind':<24} {'outcome':<15} {'dur_s':>7} {'fps':>5} "
        f"{'kept_s':>7} {'course':>7}  {'gait_window_s':<14} path",
    ]
    for t in tiles:
        kept, factor = plan.kept(t), plan.factor(t)
        win = gait_window(t, args.gait_seconds)
        lines.append(
            f"{t.index:>2}  {t.label:<30} {t.kind:<24} {t.outcome or '-':<15} "
            f"{(f'{t.duration:.1f}' if t.duration else '-'):>7} "
            f"{(f'{t.fps:g}' if t.fps and t.duration else '-'):>5} "
            f"{(f'{kept:.1f}' if kept else '-'):>7} "
            f"{(f'x{factor:.2f}' if factor else '-'):>7}  "
            f"{(f'{win[0]:.1f}-{win[1]:.1f}' if win else '-'):<14} "
            f"{t.path.relative_to(REPO) if t.path.is_relative_to(REPO) else t.path}"
            + (f"   [no video: {t.problem}]" if t.duration is None else ""))
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tiles", type=Path, default=DEFAULT_TILES, help="tile list (YAML)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    p.add_argument("--tile-size", type=_even_size, default=(320, 180),
                   help="tile WxH (default 320x180)")
    p.add_argument("--gif-tile-size", type=_size, default=None,
                   help="tile WxH in the GIFs (default: --tile-size)")
    p.add_argument("--gif-fps", type=int, default=10)
    p.add_argument("--gif-max-mb", type=float, default=40.0,
                   help="shrink a GIF's tiles, then its fps, until it fits (default 40)")
    p.add_argument("--course-seconds", type=float, default=None,
                   help="T, the length of the course grid (default: the shortest source video)")
    p.add_argument("--max-speedup", type=float, default=3.0,
                   help="course grid: keep at most this x T seconds of each video (default 3)")
    p.add_argument("--gait-seconds", type=float, default=10.0)
    args = p.parse_args()
    if args.max_speedup < 1:
        p.error("--max-speedup must be at least 1")
    if args.course_seconds is not None and args.course_seconds <= 0:
        p.error("--course-seconds must be positive")
    args.tiles = args.tiles.resolve()
    out_dir = args.out if args.out.is_absolute() else Path.cwd() / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    tiles = load_tiles(args.tiles)
    if not tiles:
        raise SystemExit(f"no tiles in {args.tiles}")
    for t in tiles:
        t.duration, t.fps, t.problem = _probe(t.path)
        state = (f"{t.duration:.1f} s at {t.fps or '?'} fps" if t.duration
                 else f"no video ({t.problem})")
        print(f"tile {t.index:>2} {t.label}: {state}", flush=True)
    plan = course_plan(tiles, args)
    print(f"course: low_fps {plan.low_fps:g}, T {plan.seconds:.2f} s, "
          f"max speed-up {plan.max_speedup:g}", flush=True)

    gif_settings = {}
    with tempfile.TemporaryDirectory(prefix="video_grid_") as tmp_name:
        tmp = Path(tmp_name)
        for mode in ("course", "gait"):
            print(f"{mode}: cutting {len(tiles)} tiles", flush=True)
            clips = []
            for t in tiles:
                clip = tmp / f"{mode}_{t.index:02d}.mp4"
                make_clip(t, mode, plan, args.gait_seconds, args.tile_size, clip)
                clips.append(clip)
            graph = _grid_graph(tiles, mode, plan, args.tile_size, args.tile_size, tmp)
            mp4 = out_dir / f"{mode}.mp4"
            write_mp4(clips, graph, plan.low_fps if mode == "course" else MP4_FPS, mp4)
            print(f"  {mp4.name}: {mp4.stat().st_size / 1e6:.1f} MB", flush=True)
            gif_settings[mode] = fit_gif(tiles, mode, plan, clips, args, out_dir / f"{mode}.gif",
                                         tmp)
            for clip in clips:
                clip.unlink(missing_ok=True)
    write_index(tiles, args, plan, gif_settings, out_dir / "tiles.txt")
    print(f"wrote {out_dir}/course.gif, course.mp4, gait.gif, gait.mp4, tiles.txt")


if __name__ == "__main__":
    main()
