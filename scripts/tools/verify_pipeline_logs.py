#!/usr/bin/env python3
"""Minimal Phase2 pipeline log verifier.

Usage:
  python scripts/tools/verify_pipeline_logs.py <logfile>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


_RE_CHUNK_TAG = re.compile(r"\[sync\]\[pipeline_chunk\]")
_RE_START = re.compile(r"\[sync\]\[pipeline_chunk\]\[start\].*chunk_idx=(\d+)")
_RE_KNN = re.compile(r"\[sync\]\[pipeline_chunk\]\[knn_done\].*chunk_idx=(\d+)")
_RE_M0 = re.compile(r"\[sync\]\[pipeline_chunk\]\[m0_done\].*chunk_idx=(\d+)")
_RE_SUMMARY = re.compile(
    r"\[sync\]\[pipeline_chunk\](?!\[)"
    r".*chunk_idx=(\d+)"
    r".*knn_ms=([0-9.]+)"
    r".*m0_ms=([0-9.]+)"
    r".*enqueue_ms=([0-9.]+)"
)
_RE_AUDIO_BEFORE_M0 = re.compile(r"\[AUDIO_BEFORE_M0\]")
_RE_CHUNK_IDX = re.compile(r"chunk_idx=(\d+)")


def _check(logfile: Path) -> int:
    text = logfile.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    fails: list[str] = []
    ok: list[str] = []

    if not any(_RE_CHUNK_TAG.search(ln) for ln in lines):
        fails.append("missing [sync][pipeline_chunk] lines")
    else:
        ok.append("found [sync][pipeline_chunk] lines")

    audio_before = [ln for ln in lines if _RE_AUDIO_BEFORE_M0.search(ln)]
    if audio_before:
        fails.append(f"AUDIO_BEFORE_M0 count={len(audio_before)}")
    else:
        ok.append("no [AUDIO_BEFORE_M0] lines")

    # Prefer stage markers when present; else summary knn/m0/enqueue fields.
    stage_events: dict[int, dict[str, int]] = {}
    for i, ln in enumerate(lines):
        for kind, rx in (
            ("start", _RE_START),
            ("knn_done", _RE_KNN),
            ("m0_done", _RE_M0),
        ):
            m = rx.search(ln)
            if m:
                cid = int(m.group(1))
                stage_events.setdefault(cid, {})[kind] = i

    summaries: list[tuple[int, float, float, float, int]] = []
    for i, ln in enumerate(lines):
        m = _RE_SUMMARY.search(ln)
        if m:
            summaries.append(
                (
                    int(m.group(1)),
                    float(m.group(2)),
                    float(m.group(3)),
                    float(m.group(4)),
                    i,
                )
            )

    chunk_idxs_seen: list[int] = []
    for ln in lines:
        if "[sync][pipeline_chunk][start]" in ln:
            m = _RE_CHUNK_IDX.search(ln)
            if m:
                chunk_idxs_seen.append(int(m.group(1)))

    if not chunk_idxs_seen and summaries:
        chunk_idxs_seen = [s[0] for s in summaries]

    if chunk_idxs_seen:
        if chunk_idxs_seen != sorted(chunk_idxs_seen):
            fails.append(f"chunk_idx not monotonic on start: {chunk_idxs_seen}")
        else:
            # allow duplicates? should be unique increasing
            if len(chunk_idxs_seen) != len(set(chunk_idxs_seen)):
                fails.append(f"duplicate chunk_idx on start: {chunk_idxs_seen}")
            else:
                ok.append(f"chunk_idx monotonic n={len(chunk_idxs_seen)}")
    else:
        fails.append("no chunk_idx start/summary lines to check monotonicity")

    # Inter-chunk parallelism: N+1 start before N m0_done (when both exist).
    if stage_events:
        bad_stage = 0
        for cid, ev in sorted(stage_events.items()):
            knn_i = ev.get("knn_done")
            m0_i = ev.get("m0_done")
            if knn_i is not None and m0_i is not None and knn_i > m0_i:
                bad_stage += 1
                fails.append(f"chunk {cid}: knn_done after m0_done")
        if bad_stage == 0 and any("knn_done" in ev for ev in stage_events.values()):
            ok.append(f"stage order knn→m0 ok for {len(stage_events)} chunks")

        parallel_ok = 0
        parallel_checked = 0
        for cid in sorted(stage_events.keys()):
            nxt = stage_events.get(cid + 1)
            if not nxt:
                continue
            m0_i = stage_events[cid].get("m0_done")
            start_next = nxt.get("start")
            if m0_i is None or start_next is None:
                continue
            parallel_checked += 1
            if start_next < m0_i:
                parallel_ok += 1
        if parallel_checked == 0:
            fails.append("could not check inter-chunk parallelism (need start+m0_done pairs)")
        elif parallel_ok == 0:
            fails.append(
                f"no evidence chunk N+1 started during chunk N M0 wait "
                f"(checked={parallel_checked})"
            )
        else:
            ok.append(
                f"inter-chunk parallel starts during M0 wait: {parallel_ok}/{parallel_checked}"
            )

    # Summary lines: knn_ms/m0_ms/enqueue_ms present + enqueue order by chunk_idx
    if summaries:
        enqueue_order = [s[0] for s in summaries]
        if enqueue_order != sorted(enqueue_order):
            fails.append(f"enqueue order not by chunk_idx: {enqueue_order}")
        else:
            ok.append(f"enqueue order by chunk_idx n={len(enqueue_order)}")

        missing_fields = 0
        for cid, knn_ms, m0_ms, enqueue_ms, _i in summaries:
            if knn_ms < 0 or m0_ms < 0 or enqueue_ms < 0:
                missing_fields += 1
        if missing_fields:
            fails.append(f"summary lines missing timing fields: {missing_fields}")
        else:
            ok.append("summary lines have knn_ms/m0_ms/enqueue_ms")

        # If stage markers exist for a chunk, summary must come after m0_done
        for cid, knn_ms, m0_ms, enqueue_ms, sum_i in summaries:
            ev = stage_events.get(cid) or {}
            m0_i = ev.get("m0_done")
            knn_i = ev.get("knn_done")
            if knn_i is not None and sum_i < knn_i:
                fails.append(f"chunk {cid}: summary before knn_done")
            if m0_i is not None and sum_i < m0_i:
                fails.append(f"chunk {cid}: summary/enqueue before m0_done")
    elif not stage_events:
        fails.append("no summary lines with knn_ms/m0_ms/enqueue_ms")

    print("=== verify_pipeline_logs ===")
    print(f"logfile: {logfile}")
    for s in ok:
        print(f"  OK  {s}")
    for f in fails:
        print(f"  FAIL {f}")

    if fails:
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: python scripts/tools/verify_pipeline_logs.py <logfile>")
        return 2
    path = Path(argv[1])
    if not path.exists():
        print(f"missing logfile: {path}")
        return 2
    return _check(path)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
