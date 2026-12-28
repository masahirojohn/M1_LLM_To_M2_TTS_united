#!/usr/bin/env python3
"""Fixed-input selfcheck: BUFFERING seq shows a newer closed mouth only.

Does not read a session log, does not start Live, and does not touch OBS.
"""
from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path


def _load(name: str, script: Path):
    spec = importlib.util.spec_from_file_location(name, script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _touch(fg_dir: Path, idx: int) -> None:
    (fg_dir / f"{idx:08d}.png").write_bytes(b"x")


def _playing_index(vcam, fg_dir: Path, target: int) -> int | None:
    """Same choice the PLAYING branch makes: audio target, else at-or-before.

    Never a frame ahead of the audio target. The idle closed-mouth pick is
    not consulted.
    """
    if vcam._fg_frame_path(fg_dir, int(target)) is not None:
        return int(target)
    fb = vcam._find_latest_fg_at_or_before(
        fg_dir=fg_dir,
        target_frame=int(target),
        hint_frame=None,
    )
    if fb is None:
        return None
    return int(fb[1])


def _close_bake(bake) -> None:
    fp = getattr(bake, "_fp", None)
    if fp is not None:
        fp.close()
        bake._fp = None


def main() -> int:
    root = Path(__file__).resolve().parents[1] / "live_runtime"
    step1 = _load("step1_mouth_bake", root / "run_mic_input_obs_realtime_step1.py")
    vcam = _load("vcam_closed_fg", root / "run_virtualcam_persistent.py")

    # Slice carry is the mouth already before the window, not a new mouth.
    carried = step1._slice_shift_timeline(
        {
            "frames": [
                {"t_ms": 0, "mouth_id": 4},
                {"t_ms": 40, "mouth_id": 0},
            ]
        },
        80,
        200,
    )
    assert step1._existing_mouth_ids_for_bake(carried, n=3, step_ms=40) == [0, 0, 0]

    # Exact t0 frame wins over the t=0 carry. Later times hold that id.
    superseded = step1._slice_shift_timeline(
        {
            "frames": [
                {"t_ms": 0, "mouth_id": 2},
                {"t_ms": 40, "mouth_id": 0},
                {"t_ms": 80, "mouth_id": 5},
            ]
        },
        40,
        160,
    )
    assert step1._existing_mouth_ids_for_bake(superseded, n=3, step_ms=40) == [
        0,
        5,
        5,
    ]

    # A frame with no mouth_id is not closed.
    unnamed = step1._slice_shift_timeline(
        {"frames": [{"t_ms": 0}, {"t_ms": 40, "mouth_id": 0}]},
        0,
        80,
    )
    assert step1._existing_mouth_ids_for_bake(unnamed, n=2, step_ms=40) == [None, 0]
    only_unnamed = step1._slice_shift_timeline(
        {"frames": [{"t_ms": 0}]},
        40,
        120,
    )
    assert step1._existing_mouth_ids_for_bake(only_unnamed, n=2, step_ms=40) == [
        None,
        None,
    ]

    frozen = 10
    pose = 7
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        fg_dir = Path(td)
        for idx in (frozen, 12, 14, 16, 18, 20, 22):
            _touch(fg_dir, idx)

        step1._b6_append_pose_bake(
            fg_dir,
            fg0=12,
            n=1,
            pose0=pose,
            mode="absolute",
            mouth_ids=[0],
        )
        step1._b6_append_pose_bake(
            fg_dir,
            fg0=14,
            n=1,
            pose0=pose,
            mode="absolute",
            mouth_ids=[3],
        )
        step1._b6_append_pose_bake(
            fg_dir,
            fg0=16,
            n=1,
            pose0=pose,
            mode="absolute",
            mouth_ids=[0],
        )
        step1._b6_append_pose_bake(
            fg_dir,
            fg0=18,
            n=1,
            pose0=pose,
            mode="absolute",
            mouth_ids=[4],
        )
        # Larger fg, no mouth_id on the row: not closed, does not erase 16.
        path = fg_dir / "_b6_fg_pose_idx.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"fg0": 20, "n": 1, "pose0": pose, "mode": "absolute"},
                    separators=(",", ":"),
                )
                + "\n"
            )
        # turn_local closed mouth is not the absolute index.
        step1._b6_append_pose_bake(
            fg_dir,
            fg0=22,
            n=1,
            pose0=pose,
            mode="turn_local",
            mouth_ids=[0],
        )
        # fg order on one bake: open, closed, open. Same line, distinct poses.
        ordered = step1._existing_mouth_ids_for_bake(
            {
                "frames": [
                    {"t_ms": 0, "mouth_id": 2},
                    {"t_ms": 40, "mouth_id": 0},
                    {"t_ms": 80, "mouth_id": 5},
                ]
            },
            n=3,
            step_ms=40,
        )
        step1._b6_append_pose_bake(
            fg_dir,
            fg0=30,
            n=3,
            pose0=40,
            mode="absolute",
            mouth_ids=ordered,
        )
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert rows[0]["mouth_ids"] == [0]
        assert rows[1]["mouth_ids"] == [3]
        assert rows[2]["mouth_ids"] == [0]
        assert rows[3]["mouth_ids"] == [4]
        assert "mouth_ids" not in rows[4]
        assert rows[6]["mouth_ids"] == [2, 0, 5]

        bake = vcam._B6PoseBakeFollow(path)
        # Newer closed mouths: 12 and 16. 18 is open and larger. 20 has no id.
        assert vcam._nonplaying_seq_fg_pick(
            bake,
            bg_pos=pose,
            target_frame=frozen,
            fg_dir=fg_dir,
            bg_mode="seq",
        ) == 16
        assert bake.latest_abs_pose_fg(pose, newer_than=frozen) == 16
        # lookup stays pose/mode for the open FG. Mouth is not part of it.
        assert bake.lookup(14) == (pose, "absolute")
        assert bake.lookup(18) == (pose, "absolute")
        assert bake.lookup(30) == (40, "absolute")
        assert bake.lookup(31) == (41, "absolute")
        assert bake.lookup(32) == (42, "absolute")

        # Only newer mouths are open: stay on the frozen frame.
        open_only = fg_dir / "open_only.jsonl"
        open_only.write_text(
            json.dumps(
                {
                    "fg0": 14,
                    "n": 1,
                    "pose0": 9,
                    "mode": "absolute",
                    "mouth_ids": [3],
                },
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        open_bake = vcam._B6PoseBakeFollow(open_only)
        assert open_bake.latest_abs_pose_fg(9, newer_than=frozen) is None
        assert vcam._nonplaying_seq_fg_pick(
            open_bake,
            bg_pos=9,
            target_frame=frozen,
            fg_dir=fg_dir,
            bg_mode="seq",
        ) == frozen
        assert open_bake.lookup(14) == (9, "absolute")

        # Newer row with no mouth_id is not treated as closed.
        missing = fg_dir / "missing.jsonl"
        missing.write_text(
            json.dumps(
                {"fg0": 14, "n": 1, "pose0": 11, "mode": "absolute"},
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        missing_bake = vcam._B6PoseBakeFollow(missing)
        assert missing_bake.latest_abs_pose_fg(11, newer_than=frozen) is None
        assert vcam._nonplaying_seq_fg_pick(
            missing_bake,
            bg_pos=11,
            target_frame=frozen,
            fg_dir=fg_dir,
            bg_mode="seq",
        ) == frozen

        # Closed mouth that is not newer than the frozen frame stays off.
        assert vcam._nonplaying_seq_fg_pick(
            bake,
            bg_pos=pose,
            target_frame=16,
            fg_dir=fg_dir,
            bg_mode="seq",
        ) == 16

        # Not seq: this pick does not move.
        assert vcam._nonplaying_seq_fg_pick(
            bake,
            bg_pos=pose,
            target_frame=frozen,
            fg_dir=fg_dir,
            bg_mode="audio",
        ) == frozen

        # PLAYING still resolves the audio target, including when newer FGs exist.
        # Exact target wins. A hole catches up only to a frame at or before it.
        assert _playing_index(vcam, fg_dir, frozen) == frozen
        assert _playing_index(vcam, fg_dir, 11) == frozen
        assert _playing_index(vcam, fg_dir, 13) == 12
        ahead = vcam._find_latest_fg_at_or_before(
            fg_dir=fg_dir,
            target_frame=frozen,
            hint_frame=18,
        )
        assert ahead is not None and ahead[1] == frozen
        _close_bake(bake)
        _close_bake(open_bake)
        _close_bake(missing_bake)

    vcam_text = (root / "run_virtualcam_persistent.py").read_text(encoding="utf-8")
    playing = vcam_text.split('if str(target["state"]) == "PLAYING":', 1)[1]
    playing = playing.split("elif args.idle_hold:", 1)[0]
    assert "latest_abs_pose_fg" not in playing
    assert "_nonplaying_seq_fg_pick" not in playing
    assert "SSOT_CATCHUP" in playing
    idle = vcam_text.split("elif args.idle_hold:", 1)[1].split(
        "if fg_path is None:", 1
    )[0]
    assert "_nonplaying_seq_fg_pick" in idle
    assert "latest_abs_pose_fg" not in idle

    print("PASS buffering_closed_fg_selfcheck")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
