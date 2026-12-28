#!/usr/bin/env python3
"""Offline self-check for Phase29 sync_meta defer-until-first-enqueue."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "live_runtime"))

from run_mic_input_obs_realtime_session_loop import (  # noqa: E402
    _commit_pending_virtualcam_sync_meta,
)
from run_mic_input_obs_realtime_step1 import (  # noqa: E402
    _make_audio_playback_state_ref,
)


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        state = root / "playback_state.json"
        meta = root / "virtualcam_sync_meta.json"
        state.write_text(
            '{"played_samples": 1000, "pending_samples": 4800, '
            '"pending_ms": 200.0, "sample_rate": 24000}',
            encoding="utf-8",
        )
        turn_state = {
            "pending_virtualcam_sync_meta": {
                "frame_offset": 183,
                "step_ms": 40,
                "turn_no": 2,
                "committed": False,
            },
            "virtualcam_sync_meta_file": meta,
            "playback_state_file": state,
            "audio_playback_state_ref": _make_audio_playback_state_ref(),
        }
        assert _commit_pending_virtualcam_sync_meta(turn_state) is True
        assert turn_state["pending_virtualcam_sync_meta"]["committed"] is True
        # Second call is a no-op.
        assert _commit_pending_virtualcam_sync_meta(turn_state) is False
        payload = json.loads(meta.read_text(encoding="utf-8"))
        assert int(payload["frame_offset"]) == 183
        # base = played + pending (where newly enqueued audio will start)
        assert int(payload["base_played_samples"]) == 1000 + 4800
        assert int(payload["turn_no"]) == 2
        with turn_state["audio_playback_state_ref"]["lock"]:
            assert (
                int(
                    turn_state["audio_playback_state_ref"][
                        "response_playback_base_samples"
                    ]
                )
                == 5800
            )

    print("OK phase29_sync_meta_defer_selfcheck")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
