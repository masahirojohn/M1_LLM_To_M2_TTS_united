#!/usr/bin/env python3
"""L5 offline: 204044 t30 COMMIT snap must not pin VC player_local_ms."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "live_runtime"))

from run_virtualcam_persistent import (  # noqa: E402
    _effective_playback_state,
    _is_commit_clock_snap,
    _resolve_ssot_target,
)

# logs/sess_en_live1_subj_20260913_204044.log t30 COMMIT / first play().
COMMIT_META = {
    "frame_offset": 3318,
    "base_played_samples": 2392092,
    "step_ms": 40,
    "playback_origin_ms": 0,
    "turn_no": 30,
}
COMMIT_SNAP = {
    "state": "REBUFFERING",
    "played_samples": 2392092,
    "player_local_ms": 99670.5,
    "sample_rate": 24000,
}
LIVE_PLAY = {
    "state": "PLAYING",
    "played_samples": 2274636,
    "player_local_ms": 94776.5,
    "sample_rate": 24000,
}
LIVE_PLUS_3S = {
    "state": "PLAYING",
    "played_samples": 2347644,
    "player_local_ms": 97818.5,
    "sample_rate": 24000,
}


def _tgt(state: dict | None) -> dict:
    return _resolve_ssot_target(
        playback_state=state,
        sync_meta=COMMIT_META,
        step_ms=40,
        frame_offset_cli=0,
    )


def main() -> int:
    frozen = _tgt(COMMIT_SNAP)
    # Before: COMMIT snap as clock → audio_ms=0 / target=fo.
    assert int(frozen["audio_ms"]) == 0, frozen
    assert int(frozen["target_frame"]) == 3318, frozen
    assert abs(float(frozen["player_local_ms"]) - 99670.5) < 0.51, frozen
    assert _is_commit_clock_snap(COMMIT_SNAP, COMMIT_META) is True

    live = _tgt(LIVE_PLAY)
    live3 = _tgt(LIVE_PLUS_3S)
    # After: live play() clock, L2 formula, not fo.
    assert int(live["audio_ms"]) == int(94776.5 - 99670.5), live
    assert int(live["audio_ms"]) < 0, live
    assert int(live["target_frame"]) < 3318, live
    assert int(live3["audio_ms"]) == int(97818.5 - 99670.5), live3
    assert int(live3["audio_ms"]) < 0, live3
    assert int(live3["target_frame"]) < 3318, live3
    assert int(live3["audio_ms"]) != int(live["audio_ms"]), (live, live3)

    # Last-good COMMIT snap must not replace UNKNOWN (no pin).
    eff, st = _effective_playback_state(
        playback_state=None,
        last_good=COMMIT_SNAP,
        last_drive_state="PLAYING",
        sync_meta=COMMIT_META,
    )
    assert eff is None, eff
    assert st == "UNKNOWN", st

    # Live play() wins over last-good COMMIT snap.
    eff2, st2 = _effective_playback_state(
        playback_state=LIVE_PLAY,
        last_good=COMMIT_SNAP,
        last_drive_state="PLAYING",
        sync_meta=COMMIT_META,
    )
    assert eff2 == LIVE_PLAY, eff2
    assert st2 == "PLAYING", st2
    followed = _tgt(eff2)
    assert int(followed["target_frame"]) != 3318, followed
    assert int(followed["audio_ms"]) != 0, followed

    # Legitimate crossing: player really at base → audio_ms=0 kept (not rejected).
    at_base = _tgt(COMMIT_SNAP)
    assert int(at_base["audio_ms"]) == 0, at_base

    print("OK phase_l5_vc_commit_clock_selfcheck")
    print(
        "[L5][204044]",
        f"snap am={int(frozen['audio_ms'])} tf={int(frozen['target_frame'])};",
        f"live am={int(live['audio_ms'])} tf={int(live['target_frame'])};",
        f"+3s am={int(live3['audio_ms'])} tf={int(live3['target_frame'])}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
