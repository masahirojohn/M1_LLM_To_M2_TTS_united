#!/usr/bin/env python3
"""Phase 25: N=2/3/4 remeasure probe (helper only; no behavior change)."""
from __future__ import annotations

import csv
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BANDS = ((0, 2000), (2000, 6000), (6000, 10000), (10000, 20000), (20000, 60000))


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    return s[int(round((len(s) - 1) * p))]


def _read_log(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if len(raw) > 4 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00":
        return raw.decode("utf-16-le")
    return raw.decode("utf-8", errors="replace")


def _band_mouth(frames: list[dict]) -> None:
    for lo, hi in BANDS:
        fr = [f for f in frames if lo <= float(f.get("t_ms", 0) or 0) < hi]
        ids = [int(f.get("mouth_id", 0) or 0) for f in fr]
        if not ids:
            print(f"  mouth {lo}-{hi}ms: n=0")
            continue
        nz = sum(1 for i in ids if i != 0)
        ch = sum(1 for a, b in zip(ids, ids[1:]) if a != b)
        uniq = len(set(ids))
        print(
            f"  mouth {lo}-{hi}ms: n={len(ids)} nz={nz} ({100.0 * nz / len(ids):.1f}%) "
            f"unique={uniq} changes={ch}"
        )


def analyze(path: Path) -> None:
    text = _read_log(path)
    sid = path.stem
    print(f"==== {sid} ====")

    m = re.search(r"start m0 tcp worker pool n=(\d+)", text)
    print(f"pool_n={m.group(1) if m else '?'}")
    mdef = re.search(r"--m0_worker_n[=\s]+(\d+)", text)
    print(f"cli_m0_worker_n_in_log={mdef.group(1) if mdef else 'n/a'}")

    # REB events with player_local_ms
    reb_events: list[tuple[float, float, int]] = []
    prev_rc = 0
    for line in text.splitlines():
        if "__AUDIO_PLAYER_RESPONSE__" not in line:
            continue
        try:
            j = json.loads(line.split("__AUDIO_PLAYER_RESPONSE__", 1)[1].strip())
        except Exception:
            continue
        rc = int(j.get("rebuffer_count") or 0)
        if rc > prev_rc:
            reb_events.append(
                (
                    float(j.get("player_local_ms") or 0.0),
                    float(j.get("pending_ms") or 0.0),
                    rc,
                )
            )
            prev_rc = rc
    mid_reb = sum(1 for pl, _, _ in reb_events if 2500.0 <= pl <= 20000.0)
    late_reb = sum(1 for pl, _, _ in reb_events if pl > 20000.0)
    print(
        f"REBUFFERING_lines={text.count('[REBUFFERING]')} "
        f"events={len(reb_events)} mid_2p5_20s={mid_reb} late_gt20s={late_reb}"
    )
    if reb_events:
        print(
            f"REBUFFERING_player_local_first={reb_events[0][0]:.0f} "
            f"last={reb_events[-1][0]:.0f}"
        )

    rows = []
    for line in text.splitlines():
        if "[sync][pipeline_chunk] " not in line or "pipeline_seq=" not in line:
            continue

        def g(k: str) -> float | None:
            m2 = re.search(rf"{k}=([0-9.]+)", line)
            return float(m2.group(1)) if m2 else None

        rows.append(
            {
                "chunk_idx": g("chunk_idx"),
                "m0_ms": g("m0_ms"),
                "m0_wait_mouth_ms": g("m0_wait_mouth_ms"),
                "m0_lock_ms": g("m0_lock_ms"),
                "m0_png_wait_ms": g("m0_png_wait_ms"),
                "queue_wait_ms": g("queue_wait_ms"),
                "enqueue_ms": g("enqueue_ms"),
                "order_wait_ms": g("order_wait_ms"),
                "push_wait_ms": g("push_wait_ms"),
            }
        )
    n = len(rows)
    lo = int(n * 0.35) if n else 0
    hi = int(n * 0.75) if n else 0
    mid = rows[lo:hi] if n else []
    print(f"pipeline_chunks={n} mid_slice={lo}:{hi}")

    def stats(label: str, key: str, src: list) -> None:
        vals = [float(r[key]) for r in src if r.get(key) is not None]
        if not vals:
            print(f"{label}.{key}: n=0")
            return
        print(
            f"{label}.{key}: n={len(vals)} p50={_pct(vals, 0.5):.1f} "
            f"p90={_pct(vals, 0.9):.1f} max={max(vals):.1f}"
        )

    for key in (
        "m0_wait_mouth_ms",
        "m0_lock_ms",
        "m0_png_wait_ms",
        "m0_ms",
        "queue_wait_ms",
        "enqueue_ms",
        "order_wait_ms",
        "push_wait_ms",
    ):
        stats("all", key, rows)
        stats("mid", key, mid)

    # enqueue arrival order
    idxs = [int(r["chunk_idx"]) for r in rows if r.get("chunk_idx") is not None]
    ordered = idxs == sorted(idxs) and len(idxs) == len(set(idxs))
    print(f"enqueue_chunk_idx_sorted_unique={ordered} n={len(idxs)}")

    for k in (
        "AUDIO_BEFORE_M0",
        r"\[sync\]\[virtualcam\]\[SSOT_WAIT\]",
        r"\[sync\]\[virtualcam\]\[SSOT_CATCHUP\]",
        r"\[sync\]\[virtualcam\]\[IDLE_BG",
        "clear_queue_sent",
        "reason=talkover_cut_in",
        "fast_inmemory=False",
        "automatic_activity_detection.disabled=True",
        "mouth_hold_extend",
        r"run_mic_input_obs_realtime_session_loop\]\[OK\]",
        "hang_used=True",
        "png_verified=False",
    ):
        print(f"count[{k}]={len(re.findall(k, text))}")

    # RSS csv (parent + m0 workers + children)
    rss_path = ROOT / "logs" / f"{sid}_rss.csv"
    if rss_path.exists():
        csv_rows = list(csv.DictReader(rss_path.open(encoding="utf-8-sig")))
        by: dict[str, list[float]] = defaultdict(list)
        for r in csv_rows:
            name = str(r.get("name") or "")
            try:
                by[name].append(float(r["rss_mb"]))
            except Exception:
                continue
        for name, xs in sorted(by.items()):
            if not xs:
                continue
            print(
                f"RSS[{name}]: n={len(xs)} first={xs[0]:.1f} p50={st.median(xs):.1f} "
                f"last={xs[-1]:.1f} max={max(xs):.1f}"
            )
        # combined active: session_loop + m0_worker rows at same tick approx via max sum of group
        parent = by.get("session_loop") or []
        m0s = by.get("m0_worker") or []
        if parent:
            print(
                f"RSS[parent]: first={parent[0]:.1f} p50={st.median(parent):.1f} "
                f"last={parent[-1]:.1f} max={max(parent):.1f}"
            )
        if m0s:
            print(
                f"RSS[m0_worker_samples]: n={len(m0s)} p50={st.median(m0s):.1f} "
                f"max={max(m0s):.1f}"
            )
        # approximate peak combined from phase24 tick lines
        combined = []
        for line in text.splitlines():
            if "[phase24][rss]" not in line:
                continue
            pm = re.search(r"parent_mb=([0-9.]+)", line)
            sm = re.search(r"m0_sum_mb=([0-9.]+)", line)
            if pm and sm:
                combined.append(float(pm.group(1)) + float(sm.group(1)))
        if combined:
            print(
                f"RSS[parent+m0_sum]: n={len(combined)} first={combined[0]:.1f} "
                f"p50={st.median(combined):.1f} last={combined[-1]:.1f} "
                f"max={max(combined):.1f}"
            )
    else:
        print("RSS csv: MISSING")

    # self-gate mouth bands
    mouth = (
        ROOT
        / "out"
        / "obs_realtime_session_loop"
        / sid
        / "turn_001"
        / "01_audio_stream_bridge"
        / "stream_mouth"
        / "mouth.json"
    )
    streamer = mouth.parent / "mouth_streamer.json"
    if mouth.exists():
        frames = json.loads(mouth.read_text(encoding="utf-8")).get("frames") or []
        print(f"[selfgate mouth.json] frames={len(frames)} last_t={frames[-1].get('t_ms') if frames else None}")
        _band_mouth(frames)
    else:
        print("[selfgate mouth.json] MISSING")

    if streamer.exists():
        stj = json.loads(streamer.read_text(encoding="utf-8"))
        dbg = stj.get("debug_frames") or []
        print(f"[selfgate streamer] debug_frames={len(dbg)}")
        for lo, hi in BANDS:
            sub = [
                d
                for d in dbg
                if lo <= float(d.get("t_ms") or 0) < hi
            ]
            nfr = len(sub)
            if not nfr:
                print(f"  streamer {lo}-{hi}ms: n=0")
                continue
            nz = sum(1 for d in sub if int(d.get("mouth_id") or 0) != 0)
            vad1 = 0
            rms_hi = 0
            for d in sub:
                meta = d.get("meta") or {}
                if int(meta.get("vad_active") or 0) == 1:
                    vad1 += 1
                if float(meta.get("rms") or 0) > 0.01:
                    rms_hi += 1
            ch = sum(
                1
                for a, b in zip(sub, sub[1:])
                if int(a.get("mouth_id") or 0) != int(b.get("mouth_id") or 0)
            )
            uniq = len({int(d.get("mouth_id") or 0) for d in sub})
            print(
                f"  streamer {lo}-{hi}ms: n={nfr} nz={nz} ({100.0 * nz / nfr:.1f}%) "
                f"unique={uniq} changes={ch} vad1={vad1}/{nfr} rms>0.01={rms_hi}"
            )
            if nfr and rms_hi > nfr * 0.3 and vad1 == 0:
                print("  !! GATE FAIL candidate: high RMS but vad_active all 0")


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: phase25_n_remeasure_probe.py <log-or-session_id> [...]")
        return 2
    for arg in sys.argv[1:]:
        p = Path(arg)
        if not p.exists():
            p = ROOT / "logs" / f"{arg}.log"
        if not p.exists() and not arg.endswith(".log"):
            p = ROOT / "logs" / arg
        analyze(p)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
