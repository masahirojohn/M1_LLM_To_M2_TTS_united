#!/usr/bin/env python3
"""Phase20 self-gate: banded mouth_id / vad_active stats for long-form sessions."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "obs_realtime_session_loop"
BANDS = ((0, 2000), (2000, 6000), (6000, 10000), (10000, 20000))


def band_stats(frames, bands=BANDS):
    rows = []
    for lo, hi in bands:
        fr = [f for f in frames if lo <= float(f.get("t_ms", 0) or 0) < hi]
        ids = [int(f.get("mouth_id", 0) or 0) for f in fr]
        nz = sum(1 for i in ids if i != 0)
        changes = sum(1 for a, b in zip(ids, ids[1:]) if a != b)
        rows.append(
            {
                "lo": lo,
                "hi": hi,
                "n": len(fr),
                "nonzero": nz,
                "pct": (100.0 * nz / len(fr) if fr else 0.0),
                "unique": len(set(ids)),
                "changes": changes,
                "ids": sorted(set(ids)),
            }
        )
    return rows


def print_rows(label, rows):
    print(f"[{label}]")
    for r in rows:
        print(
            f"  {r['lo']}-{r['hi']}ms: n={r['n']} nonzero={r['nonzero']} "
            f"({r['pct']:.1f}%) unique={r['unique']} changes={r['changes']} ids={r['ids'][:12]}"
        )


def analyze(sid: str) -> None:
    root = OUT / sid
    print(f"\n==== {sid} ====")
    if not root.exists():
        print("MISSING root")
        return

    mouth = root / "turn_001/01_audio_stream_bridge/stream_mouth/mouth.json"
    streamer = root / "turn_001/01_audio_stream_bridge/stream_mouth/mouth_streamer.json"
    if mouth.exists():
        frames = json.loads(mouth.read_text(encoding="utf-8")).get("frames") or []
        print(f"[mouth.json] frames={len(frames)}")
        print_rows("mouth.json bands", band_stats(frames))
    else:
        print("[mouth.json] MISSING")

    if streamer.exists():
        st = json.loads(streamer.read_text(encoding="utf-8"))
        meta = st.get("meta") or {}
        print(
            "meta formant_causal_emit=",
            meta.get("formant_causal_emit"),
            "parselmouth=",
            meta.get("parselmouth_available"),
        )
        dbg = st.get("debug_frames") or []
        fr = []
        for d in dbg:
            m = d.get("meta") or {}
            fr.append(
                {
                    "t_ms": d.get("t_ms"),
                    "mouth_id": d.get("mouth_id", 0),
                    "vad": m.get("vad_active"),
                    "rms": m.get("rms"),
                }
            )
        print(f"[streamer debug] frames={len(fr)}")
        for lo, hi in BANDS:
            sub = [f for f in fr if lo <= float(f.get("t_ms") or 0) < hi]
            n = len(sub)
            nz = sum(1 for f in sub if int(f.get("mouth_id") or 0) != 0)
            vad1 = sum(1 for f in sub if int(f.get("vad") or 0) == 1)
            rms_hi = sum(1 for f in sub if float(f.get("rms") or 0) > 0.01)
            changes = sum(
                1
                for a, b in zip(sub, sub[1:])
                if int(a.get("mouth_id") or 0) != int(b.get("mouth_id") or 0)
            )
            uniq = len({int(f.get("mouth_id") or 0) for f in sub})
            print(
                f"  {lo}-{hi}ms: n={n} mouth_nz={nz} ({100 * nz / n if n else 0:.1f}%) "
                f"unique={uniq} changes={changes} vad1={vad1}/{n} rms>0.01={rms_hi}"
            )
            if n and rms_hi > n * 0.3 and vad1 == 0:
                print("  !! GATE FAIL candidate: high RMS but vad_active all 0")

    chunk_root = root / "turn_001/03_stream_mouth_m0/stream_chunks"
    if chunk_root.exists():
        allf = []
        for p in sorted(chunk_root.glob("*/mouth.chunk.json")):
            for f in json.loads(p.read_text(encoding="utf-8")).get("frames") or []:
                allf.append(f)
        by = {}
        for f in allf:
            t = float(f.get("t_ms", 0) or 0)
            by.setdefault(t, f)
        frames = sorted(by.values(), key=lambda x: float(x.get("t_ms", 0) or 0))
        print(f"[chunk mouths merged] frames={len(frames)}")
        print_rows("chunk bands", band_stats(frames))


def main() -> int:
    sids = sys.argv[1:] or [
        "sess_phase10_step2_subj_20260730_190747",
        "sess_phase10_step2_subj_20260730_192848",
        "sess_phase10_step2_subj_20260730_183212",
        "sess_phase19_hol_subj_20260730_190232",
        "sess_phase10_step2_subj_20260730_140150",
        "sess_phase10_step2_subj_20260730_131822",
        "sess_phase18_m3_n2_20260730_180805",
    ]
    for sid in sids:
        analyze(sid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
