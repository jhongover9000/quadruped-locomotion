"""Watch a sim2sim course run live in the MuJoCo viewer, or record it to an mp4.

Runs scripts/sim2sim.py --course unchanged (same onboard code, same results and summary.txt)
and only adds a view of it: a camera that follows the trunk, in a desktop window or a video.

    python scripts/dev/watch_course.py gauntlet                       # live window, real time
    python scripts/dev/watch_course.py gauntlet_graded --speedup 2    # live, 2x speed
    python scripts/dev/watch_course.py gauntlet --video               # mp4 instead of a window
    python scripts/dev/watch_course.py gauntlet --seconds 10          # stop after 10 s

Run from the repo root with PYTHONPATH=src. Output (summary.txt, and the mp4 with --video)
goes to outputs/sim2sim/watch_<course>/ unless --out is given. Live viewer: drag to rotate,
right-drag to pan, scroll to zoom; double-click a body to track it, Esc to free the camera.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

CONTROL_HZ = 50
FPS = 25


class _Stop(Exception):
    pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("course", help="configs/courses/<name>.yaml: gauntlet, gauntlet_graded, ...")
    ap.add_argument("--release", default="policies/released/ppo_rough_astra_v1")
    ap.add_argument("--ladder", help="with the ladders course: which ladder")
    ap.add_argument("--video", action="store_true", help="write an mp4 instead of opening a window")
    ap.add_argument("--speedup", type=float, default=1.0, help="playback speed vs real time")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this much sim time")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=576)
    a = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import sim2sim
    from quadruped_rl.deploy.policy_runner import PolicyRunner
    from quadruped_rl.envs.backends import mujoco_cpu

    label = a.course + (f"_{a.ladder}" if a.ladder else "")
    out = a.out or Path("outputs/sim2sim") / f"watch_{label}"
    out.mkdir(parents=True, exist_ok=True)
    video_path = out / f"{label}.mp4"
    stride = max(1, int(round(CONTROL_HZ * a.speedup / FPS)))
    st = {"backend": None, "lane": None, "ready": False, "step": 0, "frames": 0, "section": None,
          "viewer": None, "renderer": None, "writer": None, "t0": None}

    orig_backend_init = mujoco_cpu.MujocoCpuBackend.__init__
    orig_lane_init = mujoco_cpu.CourseLane.__init__
    orig_step = PolicyRunner.step

    def backend_init(self, *args, **kw):
        orig_backend_init(self, *args, **kw)
        st["backend"] = self

    def lane_init(self, *args, **kw):
        orig_lane_init(self, *args, **kw)
        st["lane"] = self

    def follow_cam(cam, m):
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = int(m.jnt_bodyid[free])
        cam.distance, cam.azimuth, cam.elevation = 2.2, 120.0, -18.0

    def setup():
        b = st["backend"]
        m = b.model
        if a.video:
            import imageio.v2 as imageio
            m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.width)
            m.vis.global_.offheight = max(m.vis.global_.offheight, a.height)
            st["renderer"] = mujoco.Renderer(m, height=a.height, width=a.width)
            st["cam"] = mujoco.MjvCamera()
            follow_cam(st["cam"], m)
            st["writer"] = imageio.get_writer(str(video_path), fps=FPS, codec="libx264",
                                              quality=7, macro_block_size=16)
        else:
            import mujoco.viewer as mj_viewer
            v = mj_viewer.launch_passive(m, b.data)
            with v.lock():
                follow_cam(v.cam, m)
            st["viewer"] = v
        st["t0"] = time.perf_counter()
        st["ready"] = True

    def frame(b, lane, t):
        from PIL import Image, ImageDraw, ImageFont
        try:
            font, small = ImageFont.load_default(size=20), ImageFont.load_default(size=16)
        except TypeError:
            font = small = ImageFont.load_default()
        r = st["renderer"]
        r.update_scene(b.data, camera=st["cam"])
        img = Image.fromarray(r.render())
        d = ImageDraw.Draw(img)
        where = ""
        if lane is not None:
            x = lane.course_x(b.base_pos())
            where = f"{lane.sections[lane.section_at(x)].label}   x = {x:5.1f} m"
        d.rectangle([0, 0, a.width, 62], fill=(0, 0, 0))
        d.text((12, 6), f"sim2sim on {label}: {Path(a.release).name}, onboard code, CPU MuJoCo",
               fill=(255, 255, 255), font=small)
        d.text((12, 30), f"t = {t:5.1f} s   {where}   vx = {float(b.data.qvel[b.free_v]):4.2f} m/s"
               + (f"   ({a.speedup:g}x speed)" if a.speedup != 1 else ""),
               fill=(255, 220, 120), font=font)
        st["writer"].append_data(np.asarray(img))
        st["frames"] += 1

    def step(self):
        rec = orig_step(self)
        b, lane = st["backend"], st["lane"]
        if b is None:
            return rec
        if not st["ready"]:
            setup()
        st["step"] += 1
        t = st["step"] / CONTROL_HZ
        if lane is not None:
            k = lane.section_at(lane.course_x(b.base_pos()))
            if k != st["section"]:
                st["section"] = k
                print(f"  t = {t:6.1f} s  {lane.sections[k].label}", flush=True)
        if a.video:
            if st["step"] % stride == 0:
                frame(b, lane, t)
        else:
            v = st["viewer"]
            if not v.is_running():
                raise _Stop
            v.sync()
            lag = st["t0"] + t / a.speedup - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
        if a.seconds and t >= a.seconds:
            raise _Stop
        return rec

    mujoco_cpu.MujocoCpuBackend.__init__ = backend_init
    mujoco_cpu.CourseLane.__init__ = lane_init
    PolicyRunner.step = step
    args = ["--release", a.release, "--course", a.course, "--no-check-obs", "--out", str(out)]
    if a.ladder:
        args += ["--ladder", a.ladder]
    finished = False
    try:
        sim2sim.main(args)
        finished = True
    except _Stop:
        print("stopped early (window closed or --seconds); no summary written")
    finally:
        if st["writer"] is not None:
            st["writer"].close()
            print(f"video: {video_path.resolve()} ({st['frames']} frames)")
        v = st["viewer"]
        if v is not None:
            if finished and v.is_running():
                print("Run finished. Close the viewer window to exit.")
                while v.is_running():
                    time.sleep(0.1)
            v.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
