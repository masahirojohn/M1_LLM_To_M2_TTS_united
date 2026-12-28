#!/usr/bin/env python3
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def pcm_rms_bands(sid: str) -> None:
    root = (
        ROOT
        / "out"
        / "obs_realtime_session_loop"
        / sid
        / "turn_001"
        / "01_audio_stream_bridge"
        / "pcm_stream_chunks"
    )
    parts = [p.read_bytes() for p in sorted(root.glob("chunk_*.pcm"))]
    pcm = b"".join(parts)
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    sr = 24000
    print(f"\n{sid} samples={len(x)} dur={len(x)/sr:.2f}s")
    for lo, hi in [(0, 2), (2, 6), (6, 10), (10, 15), (15, 22)]:
        a = int(lo * sr)
        b = min(int(hi * sr), len(x))
        if b <= a:
            continue
        seg = x[a:b]
        rms = float(np.sqrt(np.mean(seg * seg)))
        step = int(0.04 * sr)
        hi_n = 0
        n = 0
        for i in range(0, len(seg) - step, step):
            n += 1
            fr = seg[i : i + step]
            if np.sqrt(np.mean(fr * fr)) > 0.01:
                hi_n += 1
        print(f"  {lo}-{hi}s: pcm_rms={rms:.4f} frames_rms>0.01={hi_n}/{n}")


if __name__ == "__main__":
    for sid in [
        "sess_phase10_step2_subj_20260730_140150",
        "sess_phase10_step2_subj_20260730_183212",
        "sess_phase10_step2_subj_20260730_222924",
        "sess_phase10_step2_subj_20260730_190747",
        "sess_phase10_step2_subj_20260730_223210",
    ]:
        pcm_rms_bands(sid)
