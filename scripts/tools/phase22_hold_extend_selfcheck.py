#!/usr/bin/env python3
"""Offline selfcheck for Phase22 until-clamped mouth gate + hold-extend."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "live_runtime"))

from run_mic_input_obs_realtime_step1 import (  # noqa: E402
    _as_frames,
    _mouth_obj_with_hold_extend,
)


def main() -> int:
    obj = {
        "frames": [
            {"t_ms": 0, "mouth_id": 1},
            {"t_ms": 40, "mouth_id": 2},
            {"t_ms": 80, "mouth_id": 3},
            {"t_ms": 120, "mouth_id": 4},
            {"t_ms": 160, "mouth_id": 5},
            {"t_ms": 200, "mouth_id": 1},
            {"t_ms": 240, "mouth_id": 2},
            {"t_ms": 280, "mouth_id": 3},
            {"t_ms": 320, "mouth_id": 4},
            {"t_ms": 360, "mouth_id": 5},
        ]
    }
    # Claim [360,480) with until=400: mouth covers until (360+40>=400) but not full t1.
    last_t = 360
    step = 40
    t0, t1, until = 360, 480, 400
    mouth_need = until if t0 < until < t1 else t1
    assert last_t + step >= mouth_need
    assert last_t + step < t1

    held, n = _mouth_obj_with_hold_extend(obj, t1_ms=t1, step_ms=step)
    assert n == 2, n  # 400 and 440
    fr = _as_frames(held)
    assert [f["t_ms"] for f in fr[-2:]] == [400, 440]
    assert all(int(f["mouth_id"]) == 5 for f in fr[-2:])
    assert all(f.get("src") == "mouth_hold_extend" for f in fr[-2:])
    # Original not mutated
    assert len(_as_frames(obj)) == 10
    print("PASS phase22 hold_extend + until gate arithmetic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
