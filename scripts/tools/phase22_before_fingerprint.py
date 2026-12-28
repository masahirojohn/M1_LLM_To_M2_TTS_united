#!/usr/bin/env python3
"""Phase22: fingerprint sporadic dropouts on a long-form session (Before/After)."""
from __future__ import annotations

import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "obs_realtime_session_loop"
BANDS = (
    (0, 2000),
    (2000, 6000),
    (6000, 10000),
    (10000, 20000),
    (20000, 30000),
    (30000, 45000),
    (45000, 60000),
    (60000, 90000),
)


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return 0.0
    i = max(0, min(len(xs) - 1, int(round((p / 100) * (len(xs) - 1)))))
    return xs[i]


def band_mouth(frames, bands=BANDS):
    rows = []
    for lo, hi in bands:
        fr = [f for f in frames if lo <= float(f.get("t_ms", 0) or 0) < hi]
        ids = [int(f.get("mouth_id", 0) or 0) for f in fr]
        nz = sum(1 for i in ids if i != 0)
        changes = sum(1 for a, b in zip(ids, ids[1:]) if a != b)
        rows.append((lo, hi, len(fr), nz, changes, sorted(set(ids))))
    return rows


def find_zero_runs(frames, rms_thr=0.01):
    """Find contiguous zero-mouth runs during high-RMS speech."""
    runs = []
    cur = None
    for f in frames:
        t = float(f.get("t_ms") or 0)
        mid = int(f.get("mouth_id") or 0)
        meta = f.get("meta") or {}
        rms = float(meta.get("rms") or f.get("rms") or 0)
        vad = int(meta.get("vad_active") or f.get("vad") or 0)
        speechy = rms > rms_thr or vad == 1
        if speechy and mid == 0:
            if cur is None:
                cur = {"t0": t, "t1": t, "n": 1, "max_rms": rms}
            else:
                cur["t1"] = t
                cur["n"] += 1
                cur["max_rms"] = max(cur["max_rms"], rms)
        else:
            if cur is not None:
                runs.append(cur)
                cur = None
    if cur is not None:
        runs.append(cur)
    return runs


def analyze_session(sid: str, log_path: Path | None = None) -> None:
    print(f"\n======== {sid} ========")
    root = OUT / sid
    streamer = root / "turn_001/01_audio_stream_bridge/stream_mouth/mouth_streamer.json"
    mouth = root / "turn_001/01_audio_stream_bridge/stream_mouth/mouth.json"
    chunk_root = root / "turn_001/03_stream_mouth_m0/stream_chunks"
    png_root = root / "turn_001/03_stream_mouth_m0"

    frames = []
    if streamer.exists():
        stj = json.loads(streamer.read_text(encoding="utf-8"))
        for d in stj.get("debug_frames") or []:
            m = d.get("meta") or {}
            frames.append(
                {
                    "t_ms": d.get("t_ms"),
                    "mouth_id": d.get("mouth_id", 0),
                    "vad": m.get("vad_active"),
                    "rms": m.get("rms"),
                    "meta": m,
                }
            )
        print(
            "streamer meta causal=",
            (stj.get("meta") or {}).get("formant_causal_emit"),
            "frames=",
            len(frames),
            "t_max=",
            max((float(f["t_ms"] or 0) for f in frames), default=0),
        )
    elif mouth.exists():
        frames = json.loads(mouth.read_text(encoding="utf-8")).get("frames") or []
        print("mouth.json frames=", len(frames))

    print("[bands mouth/vad/rms]")
    for lo, hi, n, nz, ch, ids in band_mouth(frames):
        sub = [f for f in frames if lo <= float(f.get("t_ms") or 0) < hi]
        vad1 = sum(1 for f in sub if int(f.get("vad") or 0) == 1)
        rms_hi = sum(1 for f in sub if float(f.get("rms") or 0) > 0.01)
        print(
            f"  {lo}-{hi}ms: n={n} nz={nz} ({100*nz/n if n else 0:.1f}%) "
            f"chg={ch} uniq={len(ids)} vad1={vad1}/{n} rms>0.01={rms_hi}"
        )
        if n and rms_hi > n * 0.3 and vad1 == 0:
            print("  !! GATE FAIL: high RMS but vad all 0")

    runs = find_zero_runs(frames)
    print(f"[zero-mouth runs during speechy] count={len(runs)}")
    for r in runs[:30]:
        dur = r["t1"] - r["t0"] + 40
        print(
            f"  t={r['t0']:.0f}-{r['t1']:.0f}ms dur~{dur:.0f}ms n={r['n']} max_rms={r['max_rms']:.4f}"
        )
    if len(runs) > 30:
        print(f"  ... +{len(runs)-30} more")
    short = [r for r in runs if (r["t1"] - r["t0"] + 40) <= 200]
    med = [r for r in runs if 200 < (r["t1"] - r["t0"] + 40) <= 800]
    long = [r for r in runs if (r["t1"] - r["t0"] + 40) > 800]
    print(f"  run buckets: short<=200ms={len(short)} mid={len(med)} long>800ms={len(long)}")

    # PNG coverage by global frame / chunk
    pngs = list(png_root.rglob("*.png")) if png_root.exists() else []
    print(f"[png files] count={len(pngs)}")
    # stream_chunks structure
    if chunk_root.exists():
        chunks = sorted([p for p in chunk_root.iterdir() if p.is_dir()], key=lambda p: p.name)
        missing_png = 0
        empty_mouth = 0
        mouth_nz_frames = 0
        mouth_frames = 0
        uncovered_speech = []
        for cdir in chunks:
            mj = cdir / "mouth.chunk.json"
            png_n = len(list(cdir.glob("*.png"))) + len(list(cdir.glob("**/*.png")))
            # also common layout: frames/ or out/
            if mj.exists():
                fr = json.loads(mj.read_text(encoding="utf-8")).get("frames") or []
                mouth_frames += len(fr)
                nz = sum(1 for f in fr if int(f.get("mouth_id") or 0) != 0)
                mouth_nz_frames += nz
                if nz == 0 and fr:
                    empty_mouth += 1
                # expect ~1 png per frame typically
                if fr and png_n < len(fr):
                    missing_png += 1
                    t0 = float(fr[0].get("t_ms") or 0)
                    uncovered_speech.append((cdir.name, t0, len(fr), png_n, nz))
        print(
            f"[chunks] n={len(chunks)} empty_mouth_chunks={empty_mouth} "
            f"png_short_chunks={missing_png} mouth_frames={mouth_frames} mouth_nz={mouth_nz_frames}"
        )
        for u in uncovered_speech[:25]:
            print(f"  png_short {u}")

    # Log metrics
    if log_path is None:
        cand = ROOT / "logs" / f"{sid}.log"
        log_path = cand if cand.exists() else None
    if not log_path or not log_path.exists():
        print("[log] missing")
        return
    text = log_path.read_text(encoding="utf-8", errors="replace")
    counts = Counter()
    for key in (
        "REBUFFERING",
        "AUDIO_BEFORE_M0",
        "ENQUEUE_BLOCKED",
        "SSOT_WAIT",
        "SSOT_CATCHUP",
        "IDLE_BG",
        "clear_queue",
        "hang_used=True",
        "png_verified=False",
        "TINY_PCM_DROP",
    ):
        counts[key] = text.count(key)
    print("[log counts]", dict(counts))

    # pipeline_chunk lines
    rows = []
    for line in text.splitlines():
        if "[sync][pipeline_chunk] pipeline_seq=" not in line:
            continue
        def g(name, cast=float, default=None):
            m = re.search(rf"{name}=([^\s]+)", line)
            if not m:
                return default
            v = m.group(1)
            try:
                return cast(v)
            except Exception:
                return v

        rows.append(
            {
                "idx": g("chunk_idx", int),
                "knn": g("knn_ms"),
                "m0": g("m0_ms"),
                "enq": g("enqueue_ms"),
                "qw": g("queue_wait_ms"),
                "pw": g("push_wait_ms"),
                "ow": g("order_wait_ms"),
                "tot": g("total_ms"),
                "wm": g("m0_wait_mouth_ms"),
                "lk": g("m0_lock_ms"),
                "pngw": g("m0_png_wait_ms"),
                "hang": g("hang_used", str),
                "png": g("png_verified", str),
                "end": g("enqueue_timeline_end_ms"),
            }
        )
    print(f"[pipeline_chunk] n={len(rows)}")
    if rows:
        for name, key in [
            ("knn", "knn"),
            ("m0", "m0"),
            ("queue_wait", "qw"),
            ("push_wait", "pw"),
            ("order_wait", "ow"),
            ("wait_mouth", "wm"),
            ("lock", "lk"),
            ("png_wait", "pngw"),
            ("total", "tot"),
        ]:
            xs = [r[key] for r in rows if r[key] is not None]
            print(
                f"  {name}: p50={pct(xs,50):.1f} p95={pct(xs,95):.1f} max={max(xs):.1f}"
            )
        print("  hang_true", sum(1 for r in rows if r["hang"] == "True"))
        print("  png_false", sum(1 for r in rows if r["png"] == "False"))
        high = [
            r
            for r in rows
            if (r["ow"] or 0) > 50
            or (r["qw"] or 0) > 200
            or (r["wm"] or 0) > 50
        ]
        print(f"  high wait rows={len(high)}")
        for r in high[:20]:
            print(
                f"    idx={r['idx']} end={r['end']} ow={r['ow']} qw={r['qw']} "
                f"wm={r['wm']} m0={r['m0']} pngw={r['pngw']}"
            )

    # player state transitions with player_local_ms
    reb_ms = []
    for line in text.splitlines():
        if "REBUFFERING" not in line:
            continue
        m = re.search(r"player_local_ms[=:]?\s*([\d.]+)", line)
        if not m:
            m = re.search(r'"player_local_ms":\s*([\d.]+)', line)
        if m:
            reb_ms.append(float(m.group(1)))
    if reb_ms:
        print(f"[REB player_local_ms] n={len(reb_ms)} first={reb_ms[:8]} ... last={reb_ms[-5:]}")
        # correlate with mouth zero runs
        print("[REB vs zero-mouth proximity]")
        for t in reb_ms[:25]:
            near = [
                r
                for r in runs
                if abs(((r["t0"] + r["t1"]) / 2) - t) < 1500
                or (r["t0"] - 200 <= t <= r["t1"] + 200)
            ]
            print(f"  reb@{t:.0f} near_zero_runs={len(near)} {[ (x['t0'],x['t1'],x['n']) for x in near[:3]]}")


def main():
    import sys

    sids = sys.argv[1:] or ["sess_phase10_step2_subj_20260731_145030"]
    for sid in sids:
        analyze_session(sid)


if __name__ == "__main__":
    main()
