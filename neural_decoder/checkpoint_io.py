"""Read field checkpoints across operating systems, including older training path lists."""

import json
import os
from pathlib import PurePosixPath, PureWindowsPath

import torch


def portable_args(args):
    return json.loads(json.dumps(args, default=os.fspath))


def load_checkpoint(path, *, map_location="cpu", mmap=False):
    aliases = [
        (PurePosixPath, "pathlib.PosixPath"),
        (PureWindowsPath, "pathlib.WindowsPath"),
    ]
    with torch.serialization.safe_globals(aliases):
        snapshot = torch.load(
            path, map_location=map_location, mmap=mmap, weights_only=True
        )
    if "args" in snapshot:
        snapshot["args"] = portable_args(snapshot["args"])
    return snapshot
