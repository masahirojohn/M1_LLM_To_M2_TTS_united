#!/usr/bin/env python3
"""Phase20: replay archived PCM through current MouthStreamerOC; banded mouth/VAD stats."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_M3 = Path(r"C:\dev\M3_Live_API_1_united\src")
sys.path.insert(0, str(_M3))

from m3p.live.mouth_streamer_oc import MouthOCConfig, MouthStreamerOC  # noqa: E402

BANDS = ((0, 2000), (2000, 6000), (6000, 10000), (10000, 20000), (20000, 40000))


def load_pcm(session_id: str) -> bytes:
    root = (
        _ROOT
        / "out"
        / "obs_realtime_session_loop"
        / session_id
        / "turn_001"
        / "01_audio_stream_bridge"
        / "pcm_stream_chunks"
    )
    parts = [p.read_bytes() for p in sorted(root.glob("chunk_*.pcm"))]
    if parts:
        return b"".join(parts)
    alt = root.parent / "audio_response.pcm"
    if alt.exists():
        return alt.read_bytes()
    raise FileNotFoundError(str(root))


def run(pcm: bytes, label: str) -> None:
    step_ms = 40
    sr = 24000
    step_bytes = int(sr * step_ms / 1000) * 2
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "mouth.json")
        st = MouthStreamerOC(
            out_json=out_json,
            session_id=f"phase20_replay_{label}",
            cfg=MouthOCConfig(
                step_ms=step_ms,
                window_ms=240,
                analysis_sr=16000,
                input_sr_default=sr,
                vowel_mode="formant",
                formant_window_ms=200,
            ),
        )
        off = 0
        while off + step_bytes <= len(pcm):
            st.push_pcm16_mono(pcm[off : off + step_bytes], input_sr=sr)
            off += step_bytes
        if off < len(pcm):
            st.push_pcm16_mono(pcm[off:], input_sr=sr)
        causal = (getattr(st, "_meta", {}) or {}).get("formant_causal_emit")
        frames = list(st._frames)
        print(f"== {label} formant_causal_emit={causal} frames={len(frames)} ==")
        for lo, hi in BANDS:
            fr = [f for f in frames if lo <= float(f.get("t_ms", 0) or 0) < hi]
            ids = [int(f.get("mouth_id", 0) or 0) for f in fr]
            nz = sum(1 for i in ids if i != 0)
            changes = sum(1 for a, b in zip(ids, ids[1:]) if a != b)
            vad1 = 0
            rms_hi = 0
            for f in fr:
                m = f.get("meta") or {}
                if int(m.get("vad_active") or 0) == 1:
                    vad1 += 1
                if float(m.get("rms") or 0) > 0.01:
                    rms_hi += 1
            n = len(fr)
            print(
                f"  {lo}-{hi}ms: n={n} nonzero={nz} ({100.0 * nz / n if n else 0:.1f}%) "
                f"unique={len(set(ids))} changes={changes} vad1={vad1} rms>0.01={rms_hi}"
            )


def main() -> int:
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    sids = sys.argv[2:] or [
        "sess_phase10_step2_subj_20260730_140150",
        "sess_phase10_step2_subj_20260730_183212",
        "sess_phase10_step2_subj_20260730_190747",
        "sess_phase10_step2_subj_20260730_223210",
    ]
    for sid in sids:
        print(f"\n######## SOURCE {sid} ({label}) ########")
        pcm = load_pcm(sid)
        print(f"pcm_bytes={len(pcm)} duration_s~={len(pcm) / 48000:.2f}")
        run(pcm, f"{label}_{sid[-6:]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
