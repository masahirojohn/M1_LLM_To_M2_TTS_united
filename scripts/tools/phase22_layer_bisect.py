#!/usr/bin/env python3
"""Phase22: bisect sporadic dropout layer (mouth holes vs enqueue/REB vs chunk mouth)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "obs_realtime_session_loop"


def main(sid: str) -> None:
    root = OUT / sid
    log = ROOT / "logs" / f"{sid}.log"
    text = log.read_text(encoding="utf-8", errors="replace")

    # Chunk mouths with absolute-ish t
    chunk_root = root / "turn_001/03_stream_mouth_m0/stream_chunks"
    chunks = []
    for cdir in sorted(chunk_root.iterdir(), key=lambda p: p.name):
        if not cdir.is_dir():
            continue
        mj = cdir / "mouth.chunk.json"
        if not mj.exists():
            continue
        fr = json.loads(mj.read_text(encoding="utf-8")).get("frames") or []
        if not fr:
            continue
        ids = [int(f.get("mouth_id") or 0) for f in fr]
        ts = [float(f.get("t_ms") or 0) for f in fr]
        chunks.append(
            {
                "name": cdir.name,
                "t0": min(ts),
                "t1": max(ts),
                "n": len(fr),
                "nz": sum(1 for i in ids if i),
                "chg": sum(1 for a, b in zip(ids, ids[1:]) if a != b),
            }
        )
    print(f"chunks with mouth: {len(chunks)}")
    # speechy chunks (nz>0)
    speech = [c for c in chunks if c["nz"] > 0]
    closed = [c for c in chunks if c["nz"] == 0]
    print(f"speechy={len(speech)} closed={len(closed)}")
    if speech:
        print(
            f"speech t range: {min(c['t0'] for c in speech):.0f}-{max(c['t1'] for c in speech):.0f}"
        )
    # Find gaps in speechy coverage: places where consecutive speech chunks have t gap > 120ms
    speech_sorted = sorted(speech, key=lambda c: c["t0"])
    gaps = []
    for a, b in zip(speech_sorted, speech_sorted[1:]):
        gap = b["t0"] - a["t1"]
        if gap > 120:
            gaps.append((a["name"], a["t1"], b["name"], b["t0"], gap))
    print(f"speech coverage gaps>120ms: {len(gaps)}")
    for g in gaps[:40]:
        print(f"  after {g[0]}@{g[1]:.0f} -> {g[2]}@{g[3]:.0f} gap={g[4]:.0f}ms")

    # Closed chunks interleaved inside speech range
    if speech:
        s0 = min(c["t0"] for c in speech)
        s1 = max(c["t1"] for c in speech)
        inter = [c for c in closed if s0 <= c["t0"] <= s1]
        print(f"closed chunks inside speech range [{s0:.0f},{s1:.0f}]: {len(inter)}")
        for c in inter[:30]:
            print(f"  {c['name']} t={c['t0']:.0f}-{c['t1']:.0f} n={c['n']}")

    # Pipeline rows with timeline end
    rows = []
    for line in text.splitlines():
        if "[sync][pipeline_chunk] pipeline_seq=" not in line:
            continue

        def g(name, cast=float, default=None):
            m = re.search(rf"{name}=([^\s]+)", line)
            if not m:
                return default
            try:
                return cast(m.group(1))
            except Exception:
                return m.group(1)

        rows.append(
            {
                "idx": g("chunk_idx", int),
                "end": g("enqueue_timeline_end_ms"),
                "qw": g("queue_wait_ms") or 0,
                "pw": g("push_wait_ms") or 0,
                "ow": g("order_wait_ms") or 0,
                "wm": g("m0_wait_mouth_ms") or 0,
                "m0": g("m0_ms") or 0,
                "pngw": g("m0_png_wait_ms") or 0,
                "tot": g("total_ms") or 0,
                "png": g("png_verified", str),
            }
        )
    print(f"pipeline rows={len(rows)} end_max={max((r['end'] or 0) for r in rows)}")

    # REB times
    reb = []
    for line in text.splitlines():
        if "REBUFFERING" not in line:
            continue
        m = re.search(r'"player_local_ms":\s*([\d.]+)', line) or re.search(
            r"player_local_ms[=:\s]+([\d.]+)", line
        )
        if m:
            reb.append(float(m.group(1)))
    reb_u = sorted(set(reb))
    print(f"unique REB ms: {reb_u}")

    # For each REB, show nearby pipeline stress
    for t in reb_u:
        near = [r for r in rows if r["end"] is not None and abs(r["end"] - t) <= 800]
        if not near:
            near = [r for r in rows if r["end"] is not None and abs(r["end"] - t) <= 2000]
        if not near:
            print(f"REB@{t:.0f}: no nearby pipeline rows")
            continue
        worst = max(near, key=lambda r: r["qw"] + r["ow"] + r["wm"])
        print(
            f"REB@{t:.0f}: near_n={len(near)} worst idx={worst['idx']} end={worst['end']} "
            f"qw={worst['qw']:.0f} ow={worst['ow']:.0f} pw={worst['pw']:.0f} "
            f"wm={worst['wm']:.0f} m0={worst['m0']:.0f} pngw={worst['pngw']:.0f} png={worst['png']}"
        )

    # Windows of high queue/order wait along timeline
    print("[high stress windows qw>200 or ow>50 or wm>100]")
    stress = [
        r
        for r in rows
        if r["qw"] > 200 or r["ow"] > 50 or r["wm"] > 100
    ]
    print(f"count={len(stress)}")
    # cluster by end ms / 1000
    buckets = {}
    for r in stress:
        b = int((r["end"] or 0) // 1000)
        buckets.setdefault(b, []).append(r)
    for b in sorted(buckets):
        rs = buckets[b]
        print(
            f"  {b}s: n={len(rs)} max_qw={max(r['qw'] for r in rs):.0f} "
            f"max_ow={max(r['ow'] for r in rs):.0f} max_wm={max(r['wm'] for r in rs):.0f} "
            f"max_m0={max(r['m0'] for r in rs):.0f}"
        )

    # AUDIO_BEFORE / png false context
    print("[AUDIO_BEFORE / png_verified=False context]")
    for i, line in enumerate(text.splitlines()):
        if "AUDIO_BEFORE_M0" in line or "png_verified=False" in line or "ENQUEUE_BLOCKED" in line:
            print(line[:300])

    # VirtualCam / draw gaps
    for key in ("IDLE_BG", "SSOT_WAIT", "SSOT_CATCHUP", "missing_png", "supply_gap", "FALLBACK_MOUTH"):
        print(f"count {key}={text.count(key)}")


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "sess_phase10_step2_subj_20260731_145030")
