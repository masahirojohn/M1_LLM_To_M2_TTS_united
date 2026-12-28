#!/usr/bin/env python3
"""2_1 / 2_2 stay on the live expression timeline as angry. No Live."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_LIVE = _ROOT / "scripts" / "live_runtime"
if str(_LIVE) not in sys.path:
    sys.path.insert(0, str(_LIVE))

from run_mic_input_obs_realtime_session_loop import (  # noqa: E402
    _extract_emo_ids_from_transcription,
    _normalize_emo_id,
)
from run_mic_input_obs_realtime_step1 import (  # noqa: E402
    _default_expr_chunk,
    _expr_chunk_from_live_emo_events,
    _inline_emo_id_to_expression,
)


def _speech_row(timeline: list[dict]) -> dict:
    for row in timeline:
        if str(row.get("expression") or "") == "blink":
            continue
        return row
    raise AssertionError("no speech row")


def _live_chunk(emo_id: str) -> dict:
    kept = _normalize_emo_id(emo_id)
    return _expr_chunk_from_live_emo_events(
        session_id="emo_2_angry_selfcheck",
        step_ms=40,
        fallback_emo_id="1_1",
        chunk_start_ms=0,
        chunk_end_ms=200,
        live_emo_events=[
            {
                "t_ms": 0,
                "emo_id": kept,
                "source": "output_transcription_virtual_offset",
            }
        ],
    )


def main() -> None:
    tags = _extract_emo_ids_from_transcription(
        "NOBODY calls me chicken! [emo:2_2]"
    )
    assert tags == ["2_2"]
    assert _normalize_emo_id("2_2") == "2_2"
    assert _normalize_emo_id("2_1") == "2_1"
    assert _normalize_emo_id("9_1") == "9_1"
    assert _normalize_emo_id("nope") == "1_1"

    for emo_id in ("2_2", "2_1"):
        row = _speech_row(_live_chunk(emo_id)["timeline"])
        assert row["emo_id"] == emo_id, row
        assert row["expression"] == "angry", row
        assert row["source"] == "live_emo_events"
        default_row = _speech_row(
            _default_expr_chunk(
                session_id="emo_2_angry_selfcheck",
                step_ms=40,
                inline_emo_id=emo_id,
                chunk_start_ms=0,
                chunk_end_ms=200,
            )["timeline"]
        )
        assert default_row["emo_id"] == emo_id, default_row
        assert default_row["expression"] == "angry", default_row

    sad = _speech_row(_live_chunk("9_1")["timeline"])
    assert sad["emo_id"] == "9_1" and sad["expression"] == "sad", sad
    assert _inline_emo_id_to_expression("1_1") == "happy"
    assert _inline_emo_id_to_expression("1_2") == "happy"
    assert _inline_emo_id_to_expression("9_2") == "sad"
    happy = _speech_row(
        _default_expr_chunk(
            session_id="emo_2_angry_selfcheck",
            step_ms=40,
            inline_emo_id="1_1",
        )["timeline"]
    )
    assert happy["expression"] == "happy" and happy["emo_id"] == "1_1"

    step1 = (
        _LIVE / "run_mic_input_obs_realtime_step1.py"
    ).read_text(encoding="utf-8")
    assert "emo_id_to_expression.yaml" not in step1

    print(
        "[selfcheck][ok] 2_1 and 2_2 stay emo_id with expression=angry; 9_1 stays sad",
        flush=True,
    )


if __name__ == "__main__":
    main()
