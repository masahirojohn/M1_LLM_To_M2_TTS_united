#!/usr/bin/env python3
"""Phase 18 offline: MouthStreamerOC emit lag vs PCM (helper / selfcheck).

Pushes PCM in 40ms steps and measures mouth_cov - pcm_ms after each push.
Expect structural gap≈0 after causal formant emit (Phase17 Before was ~+80ms).
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# Prefer sibling M3 src (same layout as live docs PYTHONPATH).
_ROOT = Path(__file__).resolve().parents[2]
_M3 = Path(r"C:\dev\M3_Live_API_1_united\src")
for p in (_M3, _ROOT / "src"):
    if p.is_dir():
        sys.path.insert(0, str(p))

from m3p.live.mouth_streamer_oc import MouthOCConfig, MouthStreamerOC  # noqa: E402


def main() -> int:
    step_ms = 40
    sr = 24000
    # ~2s of quiet+tone so VAD/formant have something to chew on.
    n = int(sr * 2.0)
    t = np.arange(n, dtype=np.float32) / float(sr)
    x = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    pcm = (np.clip(x, -1, 1) * 32767.0).astype(np.int16).tobytes()
    step_bytes = int(sr * step_ms / 1000) * 2

    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "mouth_streamer.json")
        st = MouthStreamerOC(
            out_json=out_json,
            session_id="phase18_emit_lag",
            cfg=MouthOCConfig(
                step_ms=step_ms,
                window_ms=240,
                analysis_sr=16000,
                input_sr_default=sr,
                vowel_mode="formant",
                formant_window_ms=200,
            ),
        )
        gaps = []
        pcm_ms = 0
        off = 0
        while off + step_bytes <= len(pcm):
            chunk = pcm[off : off + step_bytes]
            off += step_bytes
            pcm_ms += step_ms
            st.push_pcm16_mono(chunk, input_sr=sr)
            n_fr = len(st._frames)
            mouth_cov = n_fr * step_ms
            gaps.append(pcm_ms - mouth_cov)

        print(f"formant_causal_emit={st._meta.get('formant_causal_emit')}")
        print(f"pushes={len(gaps)} pcm_ms={pcm_ms} frames={len(st._frames)}")
        print(
            f"gap(pcm-mouth_cov): "
            f"p50={sorted(gaps)[len(gaps)//2]} "
            f"max={max(gaps)} min={min(gaps)} "
            f"behind80={sum(1 for g in gaps if g >= 80)} "
            f"zeroish={sum(1 for g in gaps if g <= 0)}"
        )
        # Steady-state (skip first 200ms warmup for VAD/formant min length).
        steady = gaps[5:]
        if not steady:
            print("FAIL: no steady samples")
            return 1
        p50 = sorted(steady)[len(steady) // 2]
        print(f"steady_gap_p50={p50} (expect <=0 after Phase18; Before~80)")
        if p50 > 40:
            print("FAIL: structural lag still large")
            return 1
        print("PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
