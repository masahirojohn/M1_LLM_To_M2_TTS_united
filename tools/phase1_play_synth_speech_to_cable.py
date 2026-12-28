#!/usr/bin/env python3
"""Play synthetic voiced PCM into VB-Audio CABLE Input for Phase1 E2E."""
from __future__ import annotations

import argparse
import time

import numpy as np
import sounddevice as sd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=6, help="CABLE Input device index")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--delay_s", type=float, default=3.0)
    ap.add_argument("--voice_s", type=float, default=1.6)
    ap.add_argument("--tail_silence_s", type=float, default=1.2)
    args = ap.parse_args()

    sr = int(args.sr)
    t = np.arange(int(sr * float(args.voice_s)), dtype=np.float32) / float(sr)
    # Multi-tone burst with amplitude high enough for mic_vad RMS (~0.015+)
    voice = (
        0.25 * np.sin(2 * np.pi * 220 * t)
        + 0.18 * np.sin(2 * np.pi * 440 * t)
        + 0.12 * np.sin(2 * np.pi * 880 * t)
    ).astype(np.float32)
    # Amplitude envelope so it looks like speech bursts
    env = (0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t)).astype(np.float32)
    voice *= env
    silence = np.zeros(int(sr * float(args.tail_silence_s)), dtype=np.float32)
    audio = np.concatenate([voice, silence])

    print(
        f"[phase1_synth] delay_s={args.delay_s} device={args.device} "
        f"voice_s={args.voice_s} sr={sr}",
        flush=True,
    )
    time.sleep(float(args.delay_s))
    sd.play(audio, samplerate=sr, device=int(args.device), blocking=True)
    print("[phase1_synth][DONE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
