#!/usr/bin/env python3
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(sid: str) -> None:
    text = (ROOT / "logs" / f"{sid}.log").read_text(encoding="utf-8", errors="replace")
    pts = []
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
        pts.append(
            (
                float(j.get("player_local_ms") or 0),
                float(j.get("pending_ms") or 0),
                str(j.get("state") or ""),
                int(j.get("queue_size") or 0),
                int(j.get("chunk") or -1),
            )
        )
    print("points", len(pts))
    b = defaultdict(list)
    for t, p, s, q, c in pts:
        b[int(t // 1000)].append((p, q, s))
    for sec in sorted(b):
        ps = [x[0] for x in b[sec]]
        qs = [x[1] for x in b[sec]]
        reb = sum(1 for x in b[sec] if x[2] == "REBUFFERING")
        print(
            f"{sec:02d}s: n={len(ps)} pending p50={st.median(ps):.0f} "
            f"min={min(ps):.0f} max={max(ps):.0f} qsize_p50={st.median(qs):.0f} reb_lines={reb}"
        )

    # inflight / hol
    for key in ("pipeline_inflight", "hol_gap", "enqueue_order_pending", "MAX_INFLIGHT"):
        print(key, text.count(key))
    hol = []
    for line in text.splitlines():
        if "hol_gap=" in line:
            m = re.search(r"hol_gap=(\d+).*pending_n=(\d+)", line)
            if m:
                hol.append((int(m.group(1)), int(m.group(2))))
    if hol:
        print(
            f"hol events={len(hol)} max_gap={max(h[0] for h in hol)} "
            f"max_pending_n={max(h[1] for h in hol)} p50_pending_n={st.median([h[1] for h in hol]):.0f}"
        )


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "sess_phase10_step2_subj_20260731_145030")
