"""Make a SuperMimic checkpoint saved on Windows loadable on Linux.

The checkpoints on Hugging Face (Sparterr/Astra_policies) pickle their TrainConfig with pathlib.WindowsPath
values, which cannot be unpickled on Linux ("cannot instantiate 'WindowsPath' on your system"). This rewrites
every path in the stored config as a plain string; weights, optimizers and counters are untouched.

    python scripts/convert_windows_ckpt.py ckpt_0060000.pt            # writes ckpt_0060000_posix.pt
"""

from __future__ import annotations

import dataclasses
import pathlib
import sys

import torch


class _WindowsPath(pathlib.PureWindowsPath):
    """Stands in for pathlib.WindowsPath while unpickling."""


def _strip_paths(x):
    if isinstance(x, pathlib.PurePath):
        return str(x)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        for f in dataclasses.fields(x):
            object.__setattr__(x, f.name, _strip_paths(getattr(x, f.name)))
        return x
    if isinstance(x, dict):
        return {k: _strip_paths(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_strip_paths(v) for v in x)
    return x


def main() -> None:
    src = pathlib.Path(sys.argv[1])
    dst = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_posix.pt")
    original = pathlib.WindowsPath
    pathlib.WindowsPath = _WindowsPath
    try:
        ck = torch.load(src, map_location="cpu", weights_only=False)
    finally:
        pathlib.WindowsPath = original
    ck["config"] = _strip_paths(ck["config"])
    torch.save(ck, dst)
    print(f"{src} -> {dst} (iteration {ck.get('iteration')})")


if __name__ == "__main__":
    main()
