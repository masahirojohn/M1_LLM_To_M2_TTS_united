#!/usr/bin/env python3
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(sid: str) -> None:
    text = (ROOT / "logs" / f"{sid}.log").read_text(encoding="utf-8", errors="replace")
    rows = []
    for line in text.splitlines():
        if "__AUDIO_PLAYER_RESPONSE__" not in line:
            continue
        m = re.search(r"\{.*\}", line)
        if not m:
            continue
        try:
            j = json.loads(m.group(0))
        except Exception:
            continue
        rows.append(
            {
                "chunk": int(j.get("chunk") or -1),
                "samples": int(j.get("samples") or 0),
                "pending_ms": float(j.get("pending_ms") or 0),
                "player_local_ms": float(j.get("player_local_ms") or 0),
                "state": str(j.get("state") or ""),
                "qsize": int(j.get("queue_size") or 0),
            }
        )
    print("n", len(rows))
    ms = [r["samples"] / 24.0 for r in rows]  # samples/ms at 24kHz
    print(
        f"chunk_audio_ms: p50={st.median(ms):.1f} min={min(ms):.1f} max={max(ms):.1f}"
    )
    # first/last 20
    print("first10:", [(r["chunk"], r["samples"], r["pending_ms"], r["state"]) for r in rows[:10]])
    print("around REB windows:")
    for t in (720, 2160, 7800, 8880, 10080):
        near = [r for r in rows if abs(r["player_local_ms"] - t) < 200]
        print(t, [(r["chunk"], r["samples"], round(r["pending_ms"]), r["state"], r["qsize"]) for r in near[:8]])

    # pipeline total/m0 near early gap chunk 9
    pipes = []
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

        pipes.append(
            {
                "idx": g("chunk_idx", int),
                "end": g("enqueue_timeline_end_ms"),
                "knn": g("knn_ms"),
                "m0": g("m0_ms"),
                "wm": g("m0_wait_mouth_ms"),
                "qw": g("queue_wait_ms"),
                "pw": g("push_wait_ms"),
                "ow": g("order_wait_ms"),
                "tot": g("total_ms"),
                "pngw": g("m0_png_wait_ms"),
            }
        )
    print("\nchunks 0-20 pipeline:")
    for r in pipes[:21]:
        print(
            f"  idx={r['idx']} end={r['end']} knn={r['knn']:.0f} wm={r['wm']:.0f} "
            f"m0={r['m0']:.0f} pngw={r['pngw']:.0f} tot={r['tot']:.0f} "
            f"qw={r['qw']:.0f} pw={r['pw']:.0f} ow={r['ow']:.0f}"
        )
    print("\nchunks around mid REB (end 7600-10200):")
    for r in pipes:
        if r["end"] and 7600 <= r["end"] <= 10200:
            if r["tot"] > 200 or r["wm"] > 50 or r["qw"] > 50:
                print(
                    f"  idx={r['idx']} end={r['end']} knn={r['knn']:.0f} wm={r['wm']:.0f} "
                    f"m0={r['m0']:.0f} pngw={r['pngw']:.0f} tot={r['tot']:.0f} "
                    f"qw={r['qw']:.0f} pw={r['pw']:.0f} ow={r['ow']:.0f}"
                )


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "sess_phase10_step2_subj_20260731_145030")
