#!/usr/bin/env python3
"""Phase26: cross-cut residual fingerprint table (observation only; no behavior change)."""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Long / multi sets used for Phase22–25 residual cut (N=2 preferred when available).
LONG_SIDS = [
    "sess_phase10_step2_subj_20260731_230158",  # P22 keep after
    "sess_phase22_hold_subj_20260731_225238",
    "sess_phase23_seam_subj_20260801_141336",
    "sess_phase23_seam_subj_20260801_141739",
    "sess_phase23_seam_subj_20260801_141941",
    "sess_phase23_seam_subj_20260801_142058",
    "sess_phase24_after_subj_20260801_145418",
    "sess_phase24_after2_subj_20260801_150009",
    "sess_phase10_step2_subj_20260801_165233",  # P24 quality keep
    "sess_phase25_n2_20260802_132954",
]

MULTI_SIDS = [
    "sess_phase11_subj_20260731_230719",  # P22 multi
    "sess_phase22_multi_20260731_225422",
    "sess_phase24_multi_20260801_145652",
    "sess_phase11_subj_20260801_165649",  # P24 long multi
    "sess_phase24_multi12_A_20260801_213159",
    "sess_phase24_multi12_B_20260801_214408",
    "sess_phase24_multi12_B2_20260801_221109",
    "sess_phase11_subj_20260802_140224",  # P25 N=2
    "sess_phase11_subj_20260802_141124",  # P25 N=3
    "sess_phase11_subj_20260802_141638",  # P25 N=4
]


def _read_log(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if len(raw) > 4 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00":
        return raw.decode("utf-16-le")
    return raw.decode("utf-8", errors="replace")


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    return s[int(round((len(s) - 1) * p))]


def _g(line: str, key: str) -> float | None:
    m = re.search(rf"{key}=([0-9.]+)", line)
    return float(m.group(1)) if m else None


def analyze(sid: str, kind: str) -> dict:
    log = ROOT / "logs" / f"{sid}.log"
    out: dict = {"sid": sid, "kind": kind, "missing_log": not log.exists()}
    if not log.exists():
        return out
    text = _read_log(log)
    out["bytes"] = log.stat().st_size

    m = re.search(r"start m0 tcp worker pool n=(\d+)", text)
    out["pool_n"] = int(m.group(1)) if m else None
    out["fast_inmemory_false"] = "fast_inmemory=False" in text or "fast_inmemory=false" in text
    out["aad_disabled"] = "automatic_activity_detection.disabled=True" in text
    out["hold_extend"] = text.count("mouth_hold_extend")
    out["reb_lines"] = text.count("[REBUFFERING]")
    out["underrun_lines"] = text.count("active_playback_underrun")
    out["audio_before"] = text.count("AUDIO_BEFORE_M0")
    out["enqueue_blocked"] = text.count("ENQUEUE_BLOCKED")
    out["ssot_wait"] = len(re.findall(r"\[sync\]\[virtualcam\]\[SSOT_WAIT\]", text))
    out["ssot_catchup"] = len(re.findall(r"\[sync\]\[virtualcam\]\[SSOT_CATCHUP\]", text))
    out["idle_bg"] = len(re.findall(r"\[sync\]\[virtualcam\]\[IDLE_BG", text))
    out["clear_queue_sent"] = text.count("clear_queue_sent")
    out["talkover_clear"] = text.count("reason=talkover_cut_in")
    out["hang_used"] = text.count("hang_used=True")
    out["png_unverified"] = text.count("png_verified=False")
    out["stop_on_real"] = text.count("STOP_ON_REAL_AUDIO")
    out["idle_stop"] = text.count("[idle_silent_pcm][STOP")
    out["idle_start"] = text.count("[idle_silent_pcm][START]")
    out["seam_burst"] = len(re.findall(r"seam_burst=([1-9]\d*)", text))
    out["hol_pending"] = text.count("[sync][enqueue_order][pending]")
    out["gen_complete_noclear"] = text.count("marker_only") + text.count("no_clear_queue")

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
    out["reb_events"] = len(reb_events)
    out["reb_early"] = sum(1 for pl, _, _ in reb_events if pl < 2500)
    out["reb_mid"] = sum(1 for pl, _, _ in reb_events if 2500 <= pl <= 20000)
    out["reb_late"] = sum(1 for pl, _, _ in reb_events if pl > 20000)
    out["reb_pl_ms"] = [round(pl, 0) for pl, _, _ in reb_events[:12]]
    # Seam affinity: REB after STOP_ON_REAL, or REB at ~9-11s player_local (Phase23 @~9.9s)
    out["reb_near_stop_on_real"] = 0
    out["reb_seam_window_9_11s"] = sum(1 for pl, _, _ in reb_events if 9000 <= pl <= 11000)
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "STOP_ON_REAL_AUDIO" not in line:
            continue
        window = "\n".join(lines[max(0, i - 20) : i + 200])
        if "[REBUFFERING]" in window:
            out["reb_near_stop_on_real"] += 1

    # Terminal stuck: virtualcam last audio_ms with state=REBUFFERING
    vc_audio = []
    for line in lines:
        if "[sync][virtualcam] audio_ms=" not in line:
            continue
        am = _g(line, "audio_ms")
        if am is None:
            continue
        vc_audio.append((am, "state=REBUFFERING" in line))
    out["vc_last_audio_ms"] = vc_audio[-1][0] if vc_audio else None
    out["vc_tail_reb_stuck"] = 0
    if vc_audio:
        last_am = vc_audio[-1][0]
        out["vc_tail_reb_stuck"] = sum(
            1 for am, reb in vc_audio[-40:] if reb and am >= last_am - 1e-6
        )

    # Pipeline chunk metrics (summary rows only; skip [start] lines)
    rows = []
    for line in lines:
        if "[sync][pipeline_chunk]" not in line or "pipeline_seq=" not in line:
            continue
        if "[start]" in line or "knn_ms=" not in line:
            continue
        rows.append(
            {
                "chunk_idx": _g(line, "chunk_idx"),
                "timeline_end": _g(line, "enqueue_timeline_end_ms"),
                "queue_wait_ms": _g(line, "queue_wait_ms"),
                "push_wait_ms": _g(line, "push_wait_ms"),
                "order_wait_ms": _g(line, "order_wait_ms"),
                "m0_wait_mouth_ms": _g(line, "m0_wait_mouth_ms"),
                "m0_lock_ms": _g(line, "m0_lock_ms"),
                "m0_png_wait_ms": _g(line, "m0_png_wait_ms"),
                "m0_ms": _g(line, "m0_ms"),
            }
        )
    out["chunks"] = len(rows)
    if rows:
        n = len(rows)
        late = rows[int(n * 0.7) :]
        mid = rows[int(n * 0.35) : int(n * 0.75)]

        def pack(src, key):
            vals = [float(r[key]) for r in src if r.get(key) is not None]
            if not vals:
                return {"n": 0}
            return {
                "n": len(vals),
                "p50": round(_pct(vals, 0.5), 1),
                "p90": round(_pct(vals, 0.9), 1),
                "max": round(max(vals), 1),
            }

        out["all_qw"] = pack(rows, "queue_wait_ms")
        out["late_qw"] = pack(late, "queue_wait_ms")
        out["late_push"] = pack(late, "push_wait_ms")
        out["late_order"] = pack(late, "order_wait_ms")
        out["mid_wait_mouth"] = pack(mid, "m0_wait_mouth_ms")
        out["mid_lock"] = pack(mid, "m0_lock_ms")
        out["mid_png"] = pack(mid, "m0_png_wait_ms")
        # Tail spike: last 15 chunks push/qw
        tail = rows[-15:] if n >= 15 else rows
        out["tail_push"] = pack(tail, "push_wait_ms")
        out["tail_qw"] = pack(tail, "queue_wait_ms")
        out["tail_order"] = pack(tail, "order_wait_ms")
        # High push_wait chunks near end
        hi_push_tail = sum(
            1 for r in tail if (r.get("push_wait_ms") or 0) >= 200
        )
        out["tail_hi_push_ge200"] = hi_push_tail
        idxs = [int(r["chunk_idx"]) for r in rows if r.get("chunk_idx") is not None]
        out["enqueue_ordered"] = idxs == sorted(idxs) and len(idxs) == len(set(idxs))
        tmax = max((r.get("timeline_end") or 0) for r in rows)
        out["timeline_end_max"] = tmax
    else:
        out["enqueue_ordered"] = None

    # Per-turn CATCHUP / REB for multi (turn_ready / turn_NNN path markers)
    turn_catchup: dict[str, int] = Counter()
    turn_reb: dict[str, int] = Counter()
    turn_blocked: dict[str, int] = Counter()
    cur_turn = "turn_?"
    turn_idx = 0
    for line in text.splitlines():
        if "[m0_pool][turn_ready]" in line or "start m0 tcp worker pool" in line:
            # each turn_ready advances; pool start is turn0 warm
            if "[m0_pool][turn_ready]" in line:
                turn_idx += 1
                cur_turn = f"turn_{turn_idx:03d}"
        mturn = re.search(r"[\\/](turn_(\d{3}))[\\/]", line)
        if mturn:
            cur_turn = mturn.group(1)
            turn_idx = max(turn_idx, int(mturn.group(2)))
        if "SSOT_CATCHUP" in line:
            turn_catchup[cur_turn] += 1
        if "[REBUFFERING]" in line:
            turn_reb[cur_turn] += 1
        if "ENQUEUE_BLOCKED" in line:
            turn_blocked[cur_turn] += 1
    out["turns_with_catchup"] = sum(1 for v in turn_catchup.values() if v > 0)
    out["catchup_by_turn_top"] = sorted(turn_catchup.items(), key=lambda x: -x[1])[:8]
    out["reb_by_turn_top"] = sorted(turn_reb.items(), key=lambda x: -x[1])[:8]
    out["blocked_by_turn_top"] = sorted(turn_blocked.items(), key=lambda x: -x[1])[:8]
    # Late-turn dominance: turns with index >= half of max
    turn_nums = []
    for t in set(list(turn_catchup) + list(turn_reb) + list(turn_blocked)):
        m2 = re.search(r"turn_(\d+)", t)
        if m2 and t != "turn_?":
            turn_nums.append(int(m2.group(1)))
    if turn_nums:
        mid_t = (max(turn_nums) + 1) // 2
        late_c = sum(v for t, v in turn_catchup.items() if t != "turn_?" and int(t.split("_")[1]) >= mid_t)
        early_c = sum(v for t, v in turn_catchup.items() if t != "turn_?" and int(t.split("_")[1]) < mid_t)
        late_r = sum(v for t, v in turn_reb.items() if t != "turn_?" and int(t.split("_")[1]) >= mid_t)
        early_r = sum(v for t, v in turn_reb.items() if t != "turn_?" and int(t.split("_")[1]) < mid_t)
        late_b = sum(v for t, v in turn_blocked.items() if t != "turn_?" and int(t.split("_")[1]) >= mid_t)
        early_b = sum(v for t, v in turn_blocked.items() if t != "turn_?" and int(t.split("_")[1]) < mid_t)
        out["catchup_early_vs_late"] = (early_c, late_c, mid_t)
        out["reb_early_vs_late_turns"] = (early_r, late_r, mid_t)
        out["blocked_early_vs_late_turns"] = (early_b, late_b, mid_t)
        out["n_turns_seen"] = max(turn_nums)
    else:
        out["n_turns_seen"] = 0
    # Session-progress REB: player_local is cumulative across multi → late>20s = multi後半
    out["reb_session_late_gt20s"] = out["reb_late"]

    # ENQUEUE_BLOCKED near end: timeline of last blocked vs max timeline
    blocked_ends = []
    for line in text.splitlines():
        if "ENQUEUE_BLOCKED" not in line:
            continue
        te = _g(line, "enqueue_timeline_end_ms") or _g(line, "timeline_end_ms")
        if te is not None:
            blocked_ends.append(te)
    out["enqueue_blocked_timeline_ends"] = blocked_ends[-8:]
    if blocked_ends and out.get("timeline_end_max"):
        out["blocked_near_tail"] = sum(
            1 for te in blocked_ends if te >= 0.85 * float(out["timeline_end_max"])
        )
    else:
        out["blocked_near_tail"] = 0

    # Mouth self-gate (turn_001 if present)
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
    if mouth.exists():
        frames = json.loads(mouth.read_text(encoding="utf-8")).get("frames") or []
        bands = {}
        for lo, hi in ((0, 2000), (2000, 10000), (10000, 20000), (20000, 60000)):
            fr = [f for f in frames if lo <= float(f.get("t_ms") or 0) < hi]
            ids = [int(f.get("mouth_id") or 0) for f in fr]
            if not ids:
                bands[f"{lo}-{hi}"] = None
                continue
            nz = sum(1 for i in ids if i)
            ch = sum(1 for a, b in zip(ids, ids[1:]) if a != b)
            bands[f"{lo}-{hi}"] = {
                "n": len(ids),
                "nz_pct": round(100.0 * nz / len(ids), 1),
                "changes": ch,
                "unique": len(set(ids)),
            }
        out["mouth_bands"] = bands
        out["mouth_tmax"] = max((float(f.get("t_ms") or 0) for f in frames), default=0)
    else:
        out["mouth_bands"] = None

    # Fingerprint labels for this session
    fps: list[str] = []
    seam_hit = (
        out["stop_on_real"]
        and (
            out["reb_near_stop_on_real"] > 0
            or out["reb_seam_window_9_11s"] > 0
        )
    )
    if seam_hit:
        fps.append("FP_SEAM_IDLE_REAL")
    if out["reb_early"] and out["idle_start"]:
        fps.append("FP_IDLE_SHALLOW_BUF")
    # Mid REB not explained by seam window or early shallow buffer
    mid_other = out["reb_mid"] - out["reb_seam_window_9_11s"]
    if mid_other > 0 and not (out["reb_early"] and mid_other == out["reb_mid"]):
        # count residual mid REBs outside 9-11s seam band
        mid_outside = sum(
            1 for pl, _, _ in reb_events if 2500 <= pl <= 20000 and not (9000 <= pl <= 11000)
        )
        if mid_outside > 0:
            fps.append("FP_MID_REB_OTHER")
    # Terminal: ENQUEUE_BLOCKED / high push_wait / high late qw / vc stuck REB at end
    tail_qw_p50 = (out.get("tail_qw") or {}).get("p50")
    tail_push_p90 = (out.get("tail_push") or {}).get("p90")
    terminal = (
        out["enqueue_blocked"] > 0
        or out.get("tail_hi_push_ge200", 0) >= 1
        or (tail_push_p90 is not None and tail_push_p90 == tail_push_p90 and tail_push_p90 >= 100)
        or (tail_qw_p50 is not None and tail_qw_p50 == tail_qw_p50 and tail_qw_p50 >= 200)
        or out.get("vc_tail_reb_stuck", 0) >= 8
    )
    if terminal:
        fps.append("FP_TAIL_PUSH_BLOCK")
    if out["ssot_catchup"] >= 20:
        fps.append("FP_SSOT_CATCHUP_SPIKE")
    late_c = (out.get("catchup_early_vs_late") or (0, 0, 0))[1]
    early_c = (out.get("catchup_early_vs_late") or (0, 0, 0))[0]
    if out["kind"] == "multi" and late_c > early_c and late_c >= 3:
        fps.append("FP_MULTI_LATE_CATCHUP")
    late_r = (out.get("reb_early_vs_late_turns") or (0, 0, 0))[1]
    early_r = (out.get("reb_early_vs_late_turns") or (0, 0, 0))[0]
    if out["kind"] == "multi" and late_r > early_r and late_r >= 1:
        fps.append("FP_MULTI_LATE_REB")
    if out["png_unverified"] or out["hang_used"]:
        fps.append("FP_PNG_HANG")
    mw = (out.get("mid_wait_mouth") or {}).get("p90")
    if mw is not None and mw == mw and mw >= 50:
        fps.append("FP_WAIT_MOUTH")
    qw_late = (out.get("late_qw") or {}).get("p50")
    push_late = (out.get("late_push") or {}).get("p50")
    order_late = (out.get("late_order") or {}).get("p50")
    if (
        qw_late is not None
        and push_late is not None
        and order_late is not None
        and qw_late == qw_late
        and push_late == push_late
        and order_late == order_late
        and qw_late >= 80
        and push_late >= 0.7 * qw_late
        and order_late < 20
    ):
        fps.append("FP_LATE_PUSH_EQ_QW")
    mb = out.get("mouth_bands") or {}
    late_band = mb.get("10000-20000") or mb.get("20000-60000")
    if late_band and late_band["nz_pct"] < 5 and late_band["n"] >= 20:
        fps.append("FP_MOUTH_NZ_DROP")
    out["fingerprints"] = fps
    return out


def layer_of(fp: str) -> str:
    return {
        "FP_SEAM_IDLE_REAL": "idle→player seam (STOP_ON_REAL)",
        "FP_IDLE_SHALLOW_BUF": "idle / player shallow buffer",
        "FP_MID_REB_OTHER": "player pending depletion (mid)",
        "FP_TAIL_PUSH_BLOCK": "enqueue/tail (push_wait / ENQUEUE_BLOCKED)",
        "FP_SSOT_CATCHUP_SPIKE": "virtualcam SSOT display",
        "FP_MULTI_LATE_CATCHUP": "virtualcam SSOT (late turns)",
        "FP_MULTI_LATE_REB": "player / supply (late turns)",
        "FP_PNG_HANG": "M0 hang / png verify",
        "FP_WAIT_MOUTH": "mouth×claim wait",
        "FP_LATE_PUSH_EQ_QW": "enqueue push_turn (not HOL)",
        "FP_MOUTH_NZ_DROP": "mouth / VAD",
    }.get(fp, "?")


def symptom_of(fp: str) -> str:
    return {
        "FP_SEAM_IDLE_REAL": "中盤一瞬フリーズ（縫い目）",
        "FP_IDLE_SHALLOW_BUF": "序盤〜中盤一瞬フリーズ（浅バッファ）",
        "FP_MID_REB_OTHER": "中盤 REB（その他）",
        "FP_TAIL_PUSH_BLOCK": "終端停止／末尾途切れ",
        "FP_SSOT_CATCHUP_SPIKE": "画像欠落／追いつき表示",
        "FP_MULTI_LATE_CATCHUP": "多ターン後半フリーズ／画像欠",
        "FP_MULTI_LATE_REB": "多ターン後半フリーズ（REB）",
        "FP_PNG_HANG": "画像欠落（png）",
        "FP_WAIT_MOUTH": "口前線待ちによる供給崩れ",
        "FP_LATE_PUSH_EQ_QW": "後半等速崩れ（push待ち）",
        "FP_MOUTH_NZ_DROP": "口形 nz 落ち",
    }.get(fp, "?")


def main() -> int:
    args = sys.argv[1:]
    long_sids = LONG_SIDS
    multi_sids = MULTI_SIDS
    if args:
        # optional: explicit sids
        long_sids = [a for a in args if "multi" not in a and "phase11" not in a] or long_sids
        multi_sids = [a for a in args if "multi" in a or "phase11" in a] or multi_sids

    results = []
    print("======== LONG ========")
    for sid in long_sids:
        r = analyze(sid, "long")
        results.append(r)
        _print_one(r)
    print("\n======== MULTI ========")
    for sid in multi_sids:
        r = analyze(sid, "multi")
        results.append(r)
        _print_one(r)

    # Aggregate fingerprint frequency (session hits)
    fp_hits = Counter()
    fp_kind = defaultdict(Counter)
    for r in results:
        if r.get("missing_log"):
            continue
        for fp in set(r.get("fingerprints") or []):
            fp_hits[fp] += 1
            fp_kind[fp][r["kind"]] += 1

    print("\n======== FINGERPRINT TABLE (session hits) ========")
    print(
        f"{'症状':<28} {'指紋':<24} {'層':<36} {'long':>5} {'multi':>5} {'total':>5}"
    )
    for fp, total in fp_hits.most_common():
        print(
            f"{symptom_of(fp):<28} {fp:<24} {layer_of(fp):<36} "
            f"{fp_kind[fp]['long']:>5} {fp_kind[fp]['multi']:>5} {total:>5}"
        )

    # Raw event totals for priority
    print("\n======== RAW EVENT TOTALS ========")
    keys = [
        "reb_events",
        "reb_early",
        "reb_mid",
        "reb_late",
        "reb_near_stop_on_real",
        "reb_seam_window_9_11s",
        "stop_on_real",
        "enqueue_blocked",
        "ssot_catchup",
        "ssot_wait",
        "idle_bg",
        "audio_before",
        "hang_used",
        "png_unverified",
        "tail_hi_push_ge200",
        "vc_tail_reb_stuck",
    ]
    for kind in ("long", "multi"):
        subset = [r for r in results if r.get("kind") == kind and not r.get("missing_log")]
        print(f"-- {kind} n={len(subset)} --")
        for k in keys:
            s = sum(int(r.get(k) or 0) for r in subset)
            print(f"  {k}: {s}")

    # Same-type check: tail push vs multi late
    long_tail = sum(
        1
        for r in results
        if r.get("kind") == "long" and "FP_TAIL_PUSH_BLOCK" in (r.get("fingerprints") or [])
    )
    multi_late_same = sum(
        1
        for r in results
        if r.get("kind") == "multi"
        and (
            "FP_TAIL_PUSH_BLOCK" in (r.get("fingerprints") or [])
            or "FP_LATE_PUSH_EQ_QW" in (r.get("fingerprints") or [])
        )
    )
    multi_catchup = sum(
        1
        for r in results
        if r.get("kind") == "multi" and "FP_MULTI_LATE_CATCHUP" in (r.get("fingerprints") or [])
    )
    print("\n======== MERGE HINT ========")
    print(f"long sessions with FP_TAIL_PUSH_BLOCK: {long_tail}")
    print(f"multi sessions with tail-push-like FP: {multi_late_same}")
    print(f"multi sessions with FP_MULTI_LATE_CATCHUP: {multi_catchup}")
    print(
        "If multi late is mostly CATCHUP without tail push → separate from terminal; "
        "if both co-occur → consider merge under enqueue/tail."
    )

    # Invariants snapshot on N=2 long keep set
    print("\n======== INVARIANTS (selected) ========")
    for sid in (
        "sess_phase10_step2_subj_20260801_165233",
        "sess_phase25_n2_20260802_132954",
        "sess_phase11_subj_20260802_140224",
        "sess_phase24_multi12_B2_20260801_221109",
    ):
        r = next((x for x in results if x["sid"] == sid), None)
        if not r or r.get("missing_log"):
            print(f"{sid}: MISSING")
            continue
        print(
            f"{sid}: pool={r.get('pool_n')} ordered={r.get('enqueue_ordered')} "
            f"AUDIO_BEFORE={r.get('audio_before')} clear_sent={r.get('clear_queue_sent')} "
            f"talkover={r.get('talkover_clear')} hang={r.get('hang_used')} "
            f"aad={r.get('aad_disabled')} reb={r.get('reb_events')} "
            f"blocked={r.get('enqueue_blocked')} catchup={r.get('ssot_catchup')}"
        )
    return 0


def _print_one(r: dict) -> None:
    if r.get("missing_log"):
        print(f"\n---- {r['sid']} MISSING ----")
        return
    print(f"\n---- {r['sid']} ({r['kind']}) pool={r.get('pool_n')} ----")
    print(
        f"REB events={r.get('reb_events')} early/mid/late="
        f"{r.get('reb_early')}/{r.get('reb_mid')}/{r.get('reb_late')} "
        f"pl_ms={r.get('reb_pl_ms')} near_STOP={r.get('reb_near_stop_on_real')} "
        f"seam9_11={r.get('reb_seam_window_9_11s')} STOP_ON_REAL={r.get('stop_on_real')} "
        f"vc_tail_reb_stuck={r.get('vc_tail_reb_stuck')} vc_last={r.get('vc_last_audio_ms')}"
    )
    print(
        f"ENQUEUE_BLOCKED={r.get('enqueue_blocked')} near_tail={r.get('blocked_near_tail')} "
        f"ends={r.get('enqueue_blocked_timeline_ends')} "
        f"tail_hi_push_ge200={r.get('tail_hi_push_ge200')} "
        f"tail_push={r.get('tail_push')} tail_qw={r.get('tail_qw')}"
    )
    print(
        f"CATCHUP={r.get('ssot_catchup')} WAIT={r.get('ssot_wait')} IDLE_BG={r.get('idle_bg')} "
        f"AUDIO_BEFORE={r.get('audio_before')} hang={r.get('hang_used')} "
        f"png_false={r.get('png_unverified')} hold_extend={r.get('hold_extend')}"
    )
    print(
        f"late qw/push/order p50="
        f"{(r.get('late_qw') or {}).get('p50')}/"
        f"{(r.get('late_push') or {}).get('p50')}/"
        f"{(r.get('late_order') or {}).get('p50')} "
        f"mid wait_mouth/lock/png p90="
        f"{(r.get('mid_wait_mouth') or {}).get('p90')}/"
        f"{(r.get('mid_lock') or {}).get('p90')}/"
        f"{(r.get('mid_png') or {}).get('p90')} "
        f"ordered={r.get('enqueue_ordered')} chunks={r.get('chunks')} "
        f"tmax={r.get('timeline_end_max')}"
    )
    if r.get("kind") == "multi":
        print(
            f"turns~={r.get('n_turns_seen')} catchup_early/late={r.get('catchup_early_vs_late')} "
            f"reb_early/late_turns={r.get('reb_early_vs_late_turns')} "
            f"catchup_top={r.get('catchup_by_turn_top')} reb_top={r.get('reb_by_turn_top')}"
        )
    if r.get("mouth_bands"):
        print(f"mouth_bands={r.get('mouth_bands')} tmax={r.get('mouth_tmax')}")
    print(f"FPs={r.get('fingerprints')}")


if __name__ == "__main__":
    raise SystemExit(main())
