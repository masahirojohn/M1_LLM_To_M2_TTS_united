#!/usr/bin/env python3
"""Phase B5/B5hf/B5hf2: pose slice clock binds to PLAYING ideal_base (no devices).

B5hf:
- seq cursor → no freeze (turn_local provisional)
- audio cursor → freeze ideal_base≈bg−audio/step
- missing → last-good (same fo) or provisional (never silent absolute 0)

B5hf2:
- ok_audio freeze only when cursor.frame_offset == turn fo
- prior-turn PLAYING audio (stale fo) → fo_wait provisional (T3 fingerprint)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "live_runtime"))

from run_mic_input_obs_realtime_step1 import (  # noqa: E402
    _AUDIO_PLAYER_IO,
    _ensure_pose_base_frame,
    _ideal_pose_base_from_displayed_bg,
    _pose_abs_window_ms,
    _provisional_displayed_pose_base,
    _read_bg_cursor_info,
    _read_bg_cursor_pose_base,
    _read_live_playback_clock,
)


def _check_window() -> None:
    t0, t1 = _pose_abs_window_ms(
        t0_ms=0, t1_ms=120, pose_base_frame=274, step_ms=40
    )
    assert (t0, t1) == (274 * 40, 274 * 40 + 120), (t0, t1)
    t0b, t1b = _pose_abs_window_ms(
        t0_ms=1000, t1_ms=1120, pose_base_frame=274, step_ms=40
    )
    assert (t0b, t1b) == (274 * 40 + 1000, 274 * 40 + 1120), (t0b, t1b)
    audio_ms = 1000
    pose_i = (t0b + (audio_ms - 1000)) // 40
    assert pose_i == 274 + (audio_ms // 40), pose_i


def _write_cursor(path: Path, **payload: object) -> None:
    body = {"type": "bg_cursor", **payload}
    path.write_text(json.dumps(body), encoding="utf-8")


def _check_cursor_snapshot() -> None:
    with tempfile.TemporaryDirectory() as td:
        cur = Path(td) / "bg_cursor.json"
        # Legacy bg_pos-only still readable.
        _write_cursor(cur, bg_pos=271, bg_mode="seq")
        assert _read_bg_cursor_pose_base(cur) == 271
        info = _read_bg_cursor_info(cur)
        assert info is not None and info["ideal_base_frame"] == 271

        ref: dict = {
            "bg_cursor_file": cur,
            "pose_base_frame": None,
            "pose_clock_mode": None,
            "pose_base_pending_logged": False,
            "pose_base_ssot": {"last_good": None, "last_good_fo": None},
            "frame_offset": 138,
            "step_ms": 40,
        }
        # seq → provisional turn_local, no freeze
        b1, m1 = _ensure_pose_base_frame(ref)
        assert (b1, m1) == (0, "turn_local")
        assert ref.get("pose_clock_mode") is None
        assert ref.get("pose_base_frame") is None

        # audio + matching fo → freeze ideal_base = 110 - 60//40 = 109
        _write_cursor(
            cur,
            bg_pos=110,
            bg_mode="audio",
            audio_ms=60,
            step_ms=40,
            ideal_base_frame=109,
            frame_offset=138,
        )
        b2, m2 = _ensure_pose_base_frame(ref)
        b3, m3 = _ensure_pose_base_frame(ref)
        assert (b2, m2) == (109, "absolute")
        assert (b3, m3) == (109, "absolute")
        assert int(ref["pose_base_frame"]) == 109
        assert ref["pose_clock_mode"] == "absolute"
        assert int(ref["pose_base_ssot"]["last_good"]) == 109
        assert int(ref["pose_base_ssot"]["last_good_fo"]) == 138

        # Missing cursor + same-fo last-good → absolute.
        ref_miss: dict = {
            "bg_cursor_file": Path(td) / "missing.json",
            "pose_base_frame": None,
            "pose_clock_mode": None,
            "pose_base_pending_logged": False,
            "pose_base_ssot": {"last_good": 380, "last_good_fo": 504},
            "frame_offset": 504,
            "step_ms": 40,
        }
        b4, m4 = _ensure_pose_base_frame(ref_miss)
        assert (b4, m4) == (380, "absolute")
        assert ref_miss["pose_clock_mode"] == "absolute"

        # Missing + cross-fo last-good → provisional (not previous-turn absolute).
        ref_miss_fo: dict = {
            "bg_cursor_file": Path(td) / "missing2.json",
            "pose_base_frame": None,
            "pose_clock_mode": None,
            "pose_base_pending_logged": False,
            "pose_base_ssot": {"last_good": 380, "last_good_fo": 174},
            "frame_offset": 330,
            "step_ms": 40,
        }
        b5, m5 = _ensure_pose_base_frame(ref_miss_fo)
        assert (b5, m5) == (0, "turn_local")
        assert ref_miss_fo.get("pose_clock_mode") is None

        # Missing + no last-good → provisional turn_local (not absolute-at-0).
        ref_tl: dict = {
            "bg_cursor_file": Path(td) / "missing3.json",
            "pose_base_frame": None,
            "pose_clock_mode": None,
            "pose_base_pending_logged": False,
            "pose_base_ssot": {"last_good": None, "last_good_fo": None},
            "frame_offset": 0,
            "step_ms": 40,
        }
        b6, m6 = _ensure_pose_base_frame(ref_tl)
        assert (b6, m6) == (0, "turn_local")
        assert ref_tl.get("pose_clock_mode") is None


def _check_t3_stale_playing_fo() -> None:
    """162517 T3: prior-turn PLAYING audio must not freeze new fo.

    Before: ok_audio freeze pose_base=301 at fo=330 while cursor still old turn;
    later enter_playing RELOCK ideal≈457 → |gap|≈156.
    After: fo_wait provisional until cursor.fo==330 audio → freeze 457.
    """
    with tempfile.TemporaryDirectory() as td:
        cur = Path(td) / "bg_cursor.json"
        ref: dict = {
            "bg_cursor_file": cur,
            "pose_base_frame": None,
            "pose_clock_mode": None,
            "pose_base_pending_logged": False,
            "pose_base_ssot": {"last_good": 299, "last_good_fo": 174},
            "frame_offset": 330,
            "step_ms": 40,
        }
        # Stale prior-turn PLAYING cursor (fo=174, ideal≈301).
        _write_cursor(
            cur,
            bg_pos=400,
            bg_mode="audio",
            audio_ms=3960,
            step_ms=40,
            ideal_base_frame=301,
            frame_offset=174,
        )
        b1, m1 = _ensure_pose_base_frame(ref)
        assert (b1, m1) == (0, "turn_local")
        assert ref.get("pose_clock_mode") is None
        assert ref.get("pose_base_frame") is None

        # New-fo enter_playing RELOCK cursor.
        _write_cursor(
            cur,
            bg_pos=457,
            bg_mode="audio",
            audio_ms=0,
            step_ms=40,
            ideal_base_frame=457,
            frame_offset=330,
        )
        b2, m2 = _ensure_pose_base_frame(ref)
        assert (b2, m2) == (457, "absolute")
        assert int(ref["pose_base_frame"]) == 457
        gap = abs(457 - 457)
        assert gap < 2


def _check_t2_index_match() -> None:
    """B4 T2 table: after pose_base=274, pose_i == bg_pos at listed audio_ms."""
    samples = [
        (0, 274),
        (250, 280),
        (1000, 299),
        (3000, 349),
        (4000, 374),
        (5600, 414),
    ]
    pose_base = 274
    step = 40
    for audio_ms, bg_pos in samples:
        t0, _ = _pose_abs_window_ms(
            t0_ms=int(audio_ms),
            t1_ms=int(audio_ms) + step,
            pose_base_frame=pose_base,
            step_ms=step,
        )
        pose_i = int(t0 // step)
        assert pose_i == int(bg_pos), (audio_ms, pose_i, bg_pos)


def _check_t1_ideal_vs_idle_snap() -> None:
    """T1 fingerprint: idle snap 82 vs RELOCK ideal≈109 → old gap≈-27."""
    idle_snap = 82
    relock_bg = 110
    relock_a = 60
    ideal = relock_bg - relock_a // 40
    assert ideal == 109
    old_gap = (idle_snap + relock_a / 40.0) - float(relock_bg)
    new_gap = (ideal + relock_a / 40.0) - float(relock_bg)
    assert abs(old_gap) > 20
    assert abs(new_gap) < 2.0


def _check_legacy_audio_no_fo_turn0() -> None:
    """T1 compat: legacy audio cursor without fo may freeze only at turn_fo==0."""
    with tempfile.TemporaryDirectory() as td:
        cur = Path(td) / "bg_cursor.json"
        _write_cursor(
            cur,
            bg_pos=110,
            bg_mode="audio",
            audio_ms=60,
            step_ms=40,
            ideal_base_frame=109,
        )
        ref0: dict = {
            "bg_cursor_file": cur,
            "pose_base_frame": None,
            "pose_clock_mode": None,
            "pose_base_pending_logged": False,
            "pose_base_ssot": {"last_good": None, "last_good_fo": None},
            "frame_offset": 0,
            "step_ms": 40,
        }
        b0, m0 = _ensure_pose_base_frame(ref0)
        assert (b0, m0) == (109, "absolute")

        ref1: dict = {
            "bg_cursor_file": cur,
            "pose_base_frame": None,
            "pose_clock_mode": None,
            "pose_base_pending_logged": False,
            "pose_base_ssot": {"last_good": None, "last_good_fo": None},
            "frame_offset": 174,
            "step_ms": 40,
        }
        b1, m1 = _ensure_pose_base_frame(ref1)
        assert (b1, m1) == (0, "turn_local")
        assert ref1.get("pose_clock_mode") is None


def _check_fo_wait_displayed_bg_same_frame() -> None:
    """Line 49352: display_bg 1535 and turn-local pose 0 are one absolute frame.

    Relock identity: bg 1402 at audio_ms -5314 → ideal 1535.
    At playback audio_ms 16, local frame is still 1535 (16//40 == 0).
    The stale cursor ideal 1262 is not frozen and is not the slice index.
    """
    step = 40
    relock_bg = 1402
    relock_audio_ms = -5314
    ideal = _ideal_pose_base_from_displayed_bg(
        bg_pos=relock_bg,
        played_samples=2160720,
        pending_ms=0.0,
        sample_rate=24000,
        step_ms=step,
        committed_base_samples=2160720 + int(round(5314.0 * 24000 / 1000.0)),
    )
    assert ideal == 1535, ideal
    assert relock_bg - (relock_audio_ms // step) == 1535
    # audio_ms 16 stays on that same frame.
    assert 1535 + (16 // step) == 1535

    # fo_wait cursor: displayed bg 1391, previous-turn ideal 1262, fo 2634.
    # Queue until this turn's audio starts is 5760ms → slice 1535, not 0 or 1262.
    played = 2160720
    pending_ms = 5760.0
    got = _ideal_pose_base_from_displayed_bg(
        bg_pos=1391,
        played_samples=played,
        pending_ms=pending_ms,
        sample_rate=24000,
        step_ms=step,
    )
    assert got == 1535, got
    assert got != 0
    assert got != 1262
    t0, t1 = _pose_abs_window_ms(
        t0_ms=0, t1_ms=120, pose_base_frame=int(got), step_ms=step
    )
    assert (t0, t1) == (1535 * step, 1535 * step + 120), (t0, t1)
    assert t0 // step == 1535

    # Missing clock does not invent index 0.
    assert (
        _ideal_pose_base_from_displayed_bg(
            bg_pos=1535,
            played_samples=0,
            pending_ms=0.0,
            sample_rate=24000,
            step_ms=step,
        )
        is None
    )

    # After new audio is queued, the committed origin still yields 1535.
    # played+pending would walk forward with the extra queued samples.
    committed = played + int(round(5314.0 * 24000 / 1000.0))
    held = _ideal_pose_base_from_displayed_bg(
        bg_pos=relock_bg,
        played_samples=played,
        pending_ms=5314.0 + 100.0,
        sample_rate=24000,
        step_ms=step,
        committed_base_samples=committed,
    )
    assert held == 1535, held

    with tempfile.TemporaryDirectory() as td:
        cur = Path(td) / "bg_cursor.json"
        _write_cursor(
            cur,
            bg_pos=1391,
            bg_mode="audio",
            audio_ms=5160,
            step_ms=step,
            ideal_base_frame=1262,
            frame_offset=2634,
        )
        ref: dict = {
            "bg_cursor_file": cur,
            "pose_base_frame": None,
            "pose_clock_mode": None,
            "pose_base_pending_logged": False,
            "pose_provisional_abs": None,
            "pose_base_ssot": {"last_good": 1262, "last_good_fo": 2634},
            "frame_offset": 2907,
            "step_ms": step,
            "lock": None,
        }
        b1, m1 = _ensure_pose_base_frame(ref)
        assert (b1, m1) == (0, "turn_local")
        assert ref.get("pose_base_frame") is None
        assert ref.get("pose_clock_mode") is None

        playback = {
            "lock": None,
            "played_samples": played,
            "pending_ms": pending_ms,
            "sample_rate": 24000,
            "response_playback_base_samples": 0,
        }
        prev_ref = _AUDIO_PLAYER_IO.get("playback_ref")
        prev_file = _AUDIO_PLAYER_IO.get("playback_state_file")
        _AUDIO_PLAYER_IO["playback_ref"] = playback
        _AUDIO_PLAYER_IO["playback_state_file"] = None
        try:
            live = _provisional_displayed_pose_base(ref)
        finally:
            _AUDIO_PLAYER_IO["playback_ref"] = prev_ref
            _AUDIO_PLAYER_IO["playback_state_file"] = prev_file
        assert live == 1535, live
        assert ref.get("pose_base_frame") is None
        assert ref.get("pose_clock_mode") is None

        # Turn-start seed is ~4s behind. The state file is the live clock.
        # Using the seed with the live bg_pos would land near 1635, not 1535.
        stale = {
            "lock": None,
            "played_samples": 2061504,
            "pending_ms": 9760.0,
            "sample_rate": 24000,
            "response_playback_base_samples": 0,
        }
        state = Path(td) / "playback_state.json"
        state.write_text(
            json.dumps(
                {
                    "played_samples": played,
                    "pending_ms": pending_ms,
                    "sample_rate": 24000,
                    "state": "PLAYING",
                }
            ),
            encoding="utf-8",
        )
        _AUDIO_PLAYER_IO["playback_ref"] = stale
        _AUDIO_PLAYER_IO["playback_state_file"] = state
        try:
            clock = _read_live_playback_clock(stale)
            assert clock[0] == played, clock
            assert abs(float(clock[1]) - pending_ms) < 0.1, clock
            live_file = _provisional_displayed_pose_base(ref)
        finally:
            _AUDIO_PLAYER_IO["playback_ref"] = prev_ref
            _AUDIO_PLAYER_IO["playback_state_file"] = prev_file
        assert live_file == 1535, live_file
        assert ref.get("pose_base_frame") is None

        # seq with no baked anchor uses the previous absolute line (not 0).
        _write_cursor(cur, bg_pos=1391, bg_mode="seq", frame_offset=2634)
        _AUDIO_PLAYER_IO["playback_ref"] = playback
        _AUDIO_PLAYER_IO["playback_state_file"] = None
        try:
            seq_live = _provisional_displayed_pose_base(ref)
        finally:
            _AUDIO_PLAYER_IO["playback_ref"] = prev_ref
            _AUDIO_PLAYER_IO["playback_state_file"] = prev_file
        assert seq_live == 1535, seq_live

        # Audio cursor keeps displayed bg − audio_ms. A baked line is not read.
        ref["pose_fg_index"] = {2763: (1, "absolute")}
        _write_cursor(
            cur,
            bg_pos=1391,
            bg_mode="audio",
            audio_ms=5160,
            step_ms=step,
            ideal_base_frame=1262,
            frame_offset=2634,
        )
        _AUDIO_PLAYER_IO["playback_ref"] = playback
        _AUDIO_PLAYER_IO["playback_state_file"] = None
        try:
            audio_ignores_line = _provisional_displayed_pose_base(ref)
        finally:
            _AUDIO_PLAYER_IO["playback_ref"] = prev_ref
            _AUDIO_PLAYER_IO["playback_state_file"] = prev_file
        assert audio_ignores_line == 1535, audio_ignores_line
        assert ref.get("pose_base_frame") is None


def _check_seq_first_bake_matches_utterance_screen() -> None:
    """Seq fo_wait first bake matches the 161946 utterance-start screen.

    Cursor is fo_wait and bg_mode is seq, so the walking bg_pos is not the
    screen at audio_ms 0. The previous committed base is not the origin.
    2220 → 630, 2712 → 1122, 3639 → 348, 4068 → 778, 4611 → 338,
    4695 → 423, 5253 → 980, 5286 → 1014.
    """
    step = 40

    def _run(
        *,
        fo: int,
        bg_pos: int,
        played: int,
        pending_ms: float,
        committed: int,
        index: dict,
    ) -> int | None:
        with tempfile.TemporaryDirectory() as td:
            cur = Path(td) / "bg_cursor.json"
            _write_cursor(cur, bg_pos=int(bg_pos), bg_mode="seq", frame_offset=1)
            ref = {
                "bg_cursor_file": cur,
                "pose_base_frame": None,
                "pose_clock_mode": None,
                "pose_base_pending_logged": False,
                "pose_provisional_abs": None,
                "pose_fg_index": index,
                "pose_base_ssot": {"last_good": None, "last_good_fo": None},
                "frame_offset": int(fo),
                "step_ms": step,
                "lock": None,
            }
            playback = {
                "lock": None,
                "played_samples": int(played),
                "pending_ms": float(pending_ms),
                "sample_rate": 24000,
                "response_playback_base_samples": int(committed),
            }
            prev_ref = _AUDIO_PLAYER_IO.get("playback_ref")
            prev_file = _AUDIO_PLAYER_IO.get("playback_state_file")
            _AUDIO_PLAYER_IO["playback_ref"] = playback
            _AUDIO_PLAYER_IO["playback_state_file"] = None
            try:
                live = _provisional_displayed_pose_base(ref)
            finally:
                _AUDIO_PLAYER_IO["playback_ref"] = prev_ref
                _AUDIO_PLAYER_IO["playback_state_file"] = prev_file
            assert ref.get("pose_base_frame") is None
            assert ref.get("pose_clock_mode") is None
            return live

    # fo, walking bg, played, pending_ms, previous committed, anchor fg, pose, screen
    windows = (
        (2220, 511, 1365150, 2796.0, 1372494, 2150, 560, 630),
        (2712, 1041, 1735821, 160.0, 1740717, 2708, 1118, 1122),
        (3639, 282, 2477565, 1246.0, 2485581, 3607, 317, 348),
        (4068, 753, 2684253, 8220.625, 2718348, 3862, 572, 778),
        (4611, 267, 3107901, 1094.0, 3170028, 4583, 311, 338),
        (4695, 46, 3140349, 1418.625, 3134157, 4659, 386, 423),
        (5253, 943, 3672717, 54.0, 3174396, 5251, 978, 980),
        (5286, 1010, 3699501, 164.0, 3674013, 5281, 1009, 1014),
    )
    for fo, bg, played, pend, committed, anchor, pose, screen in windows:
        got = _run(
            fo=int(fo),
            bg_pos=int(bg),
            played=int(played),
            pending_ms=float(pend),
            committed=int(committed),
            index={int(anchor): (int(pose), "absolute")},
        )
        assert got == int(screen), (fo, got, screen)
        t0, _t1 = _pose_abs_window_ms(
            t0_ms=0, t1_ms=120, pose_base_frame=int(got), step_ms=step
        )
        assert t0 // step == int(screen), (fo, t0, screen)

    # turn_local hole at the pointed FG continues the previous absolute line.
    got_hole = _run(
        fo=2220,
        bg_pos=511,
        played=1365150,
        pending_ms=2796.0,
        committed=1372494,
        index={2149: (559, "absolute"), 2150: (0, "turn_local")},
    )
    assert got_hole == 630, got_hole


def _check_unaligned_line_matches_speech_screen() -> None:
    """fo_wait first bake is the previous absolute line at frame_offset.

    Nothing queued must not slice pose 0. A live clock far from that line
    is not the utterance-start screen.
    Logged speech-start screens: 1560 → 69, 1221 → 1222, 5655 → 397.
    5655's 1:1 line is 398. The queue sits 2ms before a frame boundary,
    and the screen at audio_ms 2 was 397.
    A queued seq cursor with no anchor still returns None.
    """
    step = 40

    def _run(
        *,
        fo: int,
        bg_pos: int,
        bg_mode: str,
        cursor_fo: int,
        played: int,
        pending_ms: float,
        last: int,
        last_fo: int,
    ) -> int | None:
        with tempfile.TemporaryDirectory() as td:
            cur = Path(td) / "bg_cursor.json"
            _write_cursor(
                cur,
                bg_pos=int(bg_pos),
                bg_mode=str(bg_mode),
                frame_offset=int(cursor_fo),
            )
            ref = {
                "bg_cursor_file": cur,
                "pose_base_frame": None,
                "pose_clock_mode": None,
                "pose_base_pending_logged": False,
                "pose_provisional_abs": None,
                "pose_fg_index": {},
                "pose_base_ssot": {"last_good": int(last), "last_good_fo": int(last_fo)},
                "frame_offset": int(fo),
                "step_ms": step,
                "lock": None,
            }
            playback = {
                "lock": None,
                "played_samples": int(played),
                "pending_ms": float(pending_ms),
                "sample_rate": 24000,
                "response_playback_base_samples": 0,
            }
            prev_ref = _AUDIO_PLAYER_IO.get("playback_ref")
            prev_file = _AUDIO_PLAYER_IO.get("playback_state_file")
            _AUDIO_PLAYER_IO["playback_ref"] = playback
            _AUDIO_PLAYER_IO["playback_state_file"] = None
            try:
                live = _provisional_displayed_pose_base(ref)
            finally:
                _AUDIO_PLAYER_IO["playback_ref"] = prev_ref
                _AUDIO_PLAYER_IO["playback_state_file"] = prev_file
            assert ref.get("pose_base_frame") is None
            assert ref.get("pose_clock_mode") is None
            return live

    got_1560 = _run(
        fo=1560,
        bg_pos=49,
        bg_mode="seq",
        cursor_fo=1491,
        played=1129152,
        pending_ms=0.0,
        last=0,
        last_fo=1491,
    )
    assert got_1560 == 69, got_1560
    got_1221 = _run(
        fo=1221,
        bg_pos=1057,
        bg_mode="audio",
        cursor_fo=1167,
        played=983136,
        pending_ms=1378.0,
        last=1168,
        last_fo=1167,
    )
    assert got_1221 == 1222, got_1221
    got_5655 = _run(
        fo=5655,
        bg_pos=12,
        bg_mode="audio",
        cursor_fo=5595,
        played=4093818,
        pending_ms=78.0,
        last=338,
        last_fo=5595,
    )
    assert got_5655 == 397, got_5655


def _check_220754_speech_pose_matches_screen() -> None:
    """220754 speech-start FG shows the BGV index. One frame is a miss.

    pose_base is the index at frame_offset. shown_off is the FG that was
    on screen at the first PLAYING sample, relative to frame_offset.
    """
    step = 40
    # fo, bg_pos, mode, cursor_fo, played, pending_ms, last, last_fo, shown_off, screen
    rows = (
        (1560, 49, "seq", 1491, 1129152, 0.0, 0, 1491, 0, 69),
        (2409, 499, "seq", 2367, 1794144, 0.0, 460, 2367, 0, 502),
        (3129, 295, "seq", 2832, 2356239, 40.0, 0, 2832, 0, 297),
        (3891, 244, "seq", 3864, 2926782, 0.0, 262, 3864, 0, 289),
        (3939, 42, "seq", 3891, 2939262, 0.0, 289, 3891, 0, 337),
        (4302, 612, "seq", 4251, 3209244, 0.0, 631, 4251, 0, 682),
        (5139, 463, "seq", 5031, 3802203, 0.0, 374, 5031, 1, 483),
        (5196, 14, "seq", 5139, 3819675, 0.0, 482, 5139, 1, 540),
        (5733, 477, "seq", 5655, 4120314, 0.0, 397, 5655, 0, 475),
        (5910, 607, "seq", 5733, 4287369, 40.0, 473, 5733, 0, 650),
        (6549, 1281, "audio", 6447, 4891353, 0.0, 1181, 6447, 1, 1284),
        (6579, 1308, "seq", 6549, 4916265, 0.0, 1283, 6549, 1, 1314),
        (1221, 1057, "audio", 1167, 983136, 1378.0, 1168, 1167, 0, 1222),
        (5655, 12, "audio", 5595, 4093818, 78.0, 338, 5595, 0, 397),
    )

    def _run(
        *,
        fo: int,
        bg_pos: int,
        bg_mode: str,
        cursor_fo: int,
        played: int,
        pending_ms: float,
        last: int,
        last_fo: int,
    ) -> int | None:
        with tempfile.TemporaryDirectory() as td:
            cur = Path(td) / "bg_cursor.json"
            _write_cursor(
                cur,
                bg_pos=int(bg_pos),
                bg_mode=str(bg_mode),
                frame_offset=int(cursor_fo),
            )
            ref = {
                "bg_cursor_file": cur,
                "pose_base_frame": None,
                "pose_clock_mode": None,
                "pose_base_pending_logged": False,
                "pose_provisional_abs": None,
                "pose_fg_index": {},
                "pose_base_ssot": {"last_good": int(last), "last_good_fo": int(last_fo)},
                "frame_offset": int(fo),
                "step_ms": step,
                "lock": None,
            }
            playback = {
                "lock": None,
                "played_samples": int(played),
                "pending_ms": float(pending_ms),
                "sample_rate": 24000,
                "response_playback_base_samples": 0,
            }
            prev_ref = _AUDIO_PLAYER_IO.get("playback_ref")
            prev_file = _AUDIO_PLAYER_IO.get("playback_state_file")
            _AUDIO_PLAYER_IO["playback_ref"] = playback
            _AUDIO_PLAYER_IO["playback_state_file"] = None
            try:
                return _provisional_displayed_pose_base(ref)
            finally:
                _AUDIO_PLAYER_IO["playback_ref"] = prev_ref
                _AUDIO_PLAYER_IO["playback_state_file"] = prev_file

    for fo, bg, mode, cfo, played, pend, last, last_fo, shown_off, screen in rows:
        base = _run(
            fo=int(fo),
            bg_pos=int(bg),
            bg_mode=str(mode),
            cursor_fo=int(cfo),
            played=int(played),
            pending_ms=float(pend),
            last=int(last),
            last_fo=int(last_fo),
        )
        assert base is not None, fo
        shown = int(base) + int(shown_off)
        assert shown == int(screen), (fo, base, shown, screen)


def main() -> int:
    _check_window()
    _check_cursor_snapshot()
    _check_t3_stale_playing_fo()
    _check_t2_index_match()
    _check_t1_ideal_vs_idle_snap()
    _check_legacy_audio_no_fo_turn0()
    _check_fo_wait_displayed_bg_same_frame()
    _check_seq_first_bake_matches_utterance_screen()
    _check_unaligned_line_matches_speech_screen()
    _check_220754_speech_pose_matches_screen()
    print("[phase_b5_pose_base_selfcheck] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
