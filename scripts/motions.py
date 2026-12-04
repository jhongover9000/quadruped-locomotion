"""Inspect the reference-motion library a tracking task trains on (no GPU needed).

    python scripts/motions.py                         # groups and totals
    python scripts/motions.py --group holdout         # the clips of one group
    python scripts/motions.py --check 50              # validate the first 50 clip files
    python scripts/motions.py --clip ai4a_D1_004_KAN01_001_s0
    python scripts/motions.py --robot astra_stance2 --amp   # is the library ready for AMP?

Clip names listed here can be given to  scripts/record.py <supermimic run> --clips ...

--amp checks the style clips of configs/algorithms/amp.yaml instead (amp.motions, selected
by the code AMP uses): clips per group and category, the clips and seconds AMP keeps, clip
rate against the control rate, the root body, the feature size per amp.base_height. It
exits with 1 if AMP would keep no clip or a kept clip fails a check.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from quadruped_rl.algorithms.supermimic import backend
from quadruped_rl.motions.format import validate_clip
from quadruped_rl.motions.motion_lib import MotionLibrary
from quadruped_rl.robots import load_robot
from quadruped_rl.utils.config import available, load_group


def amp_check(robot_name: str) -> int:
    """What AMP (configs/algorithms/amp.yaml) would train on for this robot, selected by the
    code AMP uses. Returns 1 if it would keep no clip or a kept clip fails a check."""
    from quadruped_rl.algorithms.amp.agent import style_clip_names
    from quadruped_rl.algorithms.amp.features import BASE_HEIGHT_MODES, clip_features

    algo = load_group("algorithms", "amp")
    m = algo["amp"]["motions"]
    sim = load_group("tasks", algo["default_task"])["sim"]
    step_dt = float(sim["physics_dt"]) * int(sim["decimation"])
    robot = load_robot(robot_name)
    try:
        lib, names = style_clip_names(algo, robot_name)
    except FileNotFoundError as e:
        print(f"AMP clip library for {robot_name} not found: {e}\n(amp.motions.dir = {m['dir']}: "
              "tried in this repository, then in $SUPERMIMIC_ROOT or third_party/supermimic)")
        return 1

    groups = set(m["groups"].split(",")) if m.get("groups") else None
    categories = set(m["categories"]) if m.get("categories") else None
    print(f"Library: {lib.directory}\n"
          f"{len(lib.rows)} clips in the manifest, {len(lib.kept())} kept\n"
          f"AMP filter: groups={m.get('groups')} categories={m.get('categories')} "
          f"exclude={m.get('exclude')}")
    counts = Counter((r.get("group") or "ungrouped", r.get("category") or "-") for r in lib.kept())
    for (group, category), n in sorted(counts.items()):
        used = ((groups is None or group in groups)
                and (categories is None or category in categories))
        print(f"  {group:<10}{category:<16}{n:5d} clips{'   AMP' if used else ''}")

    failed, off_rate, no_root, seconds, sample = [], [], [], 0.0, None
    for name in names:
        try:
            clip = lib.load(name)
            validate_clip(clip, robot.joint_names)
        except (OSError, KeyError, ValueError) as e:
            failed.append(f"{name}: {e}")
            continue
        seconds += clip.duration_s
        if abs(clip.fps * step_dt - 1.0) > 1e-6:           # the check AMPAgent._load_motions makes
            off_rate.append(f"{name}: {clip.fps:g} Hz")
        if robot.base_body not in clip.body_names:
            no_root.append(name)
        elif sample is None:
            sample = clip
    print(f"\nAMP keeps {len(names)} clips: {seconds:.1f} s ({seconds / 60:.1f} min) "
          "in those that load")
    print(f"Control rate {1.0 / step_dt:g} Hz: {len(off_rate)} kept clips at another rate")
    print(f"Root body '{robot.base_body}' in body_names: "
          f"{'yes' if not no_root else f'missing in {len(no_root)} clips'}")
    if sample is not None:
        dims = ", ".join(f"{mode} {clip_features(sample, robot.base_body, mode).shape[-1]}"
                         for mode in BASE_HEIGHT_MODES)
        print(f"Feature size per state by amp.base_height: {dims}")
    problems = failed + off_rate + [f"{n}: no body '{robot.base_body}'" for n in no_root]
    for line in problems[:20]:
        print(f"  FAIL {line}")
    if len(problems) > 20:
        print(f"  ... and {len(problems) - 20} more")
    if not names:
        print("FAIL: AMP would keep no clips (see amp.motions in configs/algorithms/amp.yaml)")
        return 1
    if problems:
        print(f"FAIL: {len(problems)} problems in the kept clips")
        return 1
    print("OK: the library is ready for AMP")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="motion_tracking", choices=available("tasks"))
    p.add_argument("--robot", default="go1", choices=available("robots"))
    p.add_argument("--group", help="list the clips of these manifest groups, e.g. holdout or train,hard")
    p.add_argument("--clip", help="describe one clip")
    p.add_argument("--check", type=int, metavar="N", help="load and validate the first N clips")
    p.add_argument("--amp", action="store_true",
                   help="check the style clips AMP would train on for --robot (exit 1 if not ready)")
    args = p.parse_args()
    if args.amp:
        sys.exit(amp_check(args.robot))

    algo = load_group("algorithms", "supermimic")
    motions = load_group("tasks", args.task)["motions"]
    robot = load_robot(args.robot)
    spec = backend.spec_name(args.robot, algo)
    root = backend.find_root(algo)
    lib = MotionLibrary(backend.resolve_path(motions["dir"], root, spec),
                        backend.resolve_path(motions.get("manifest"), root, spec))
    kept = lib.kept()
    print(f"Library: {lib.directory}\n{len(lib.rows)} clips in the manifest, {len(kept)} kept")
    for group, n in sorted(lib.groups().items()):
        role = ("training" if group in motions["train_groups"].split(",")
                else "evaluation" if group in (motions.get("eval_groups") or "").split(",") else "unused")
        print(f"  {group:<10}{n:5d} clips   ({role}; incl. mirrored copies)")

    if args.clip:
        c = lib.load(args.clip)
        validate_clip(c, robot.joint_names)
        print(f"\n{c.name}: {c.frames} frames at {c.fps:.0f} Hz = {c.duration_s:.1f} s, "
              f"mean speed {c.mean_speed(robot.base_body):.2f} m/s, {len(c.body_names)} bodies")
    if args.group:
        rows = lib.summary(robot.base_body, args.group)
        print(f"\n{len(rows)} clips in '{args.group}' (mirrored copies not listed):")
        for r in rows:
            print(f"  {r['name']:<44}{r['seconds']:7.1f} s  {r['mean_speed_mps']:6.2f} m/s")
        print(f"  total {sum(r['seconds'] for r in rows) / 60:.1f} min")
    if args.check:
        names = lib.names()[: args.check]
        for name in names:
            validate_clip(lib.load(name), robot.joint_names)
        print(f"\n{len(names)} clips validated: shapes, unit quaternions, finite values, "
              f"joint order = configs/robots/{args.robot}.yaml")


if __name__ == "__main__":
    main()
