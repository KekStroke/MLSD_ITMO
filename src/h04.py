"""Prepare equal-exposure, train-only WAV manifests for native EAT pre-training."""

import argparse
import csv
import math
import random
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from uuid import uuid4

import numpy as np

RATE = 16_000
SAMPLES = 5 * RATE
FFT = 1024
BAND_EDGES = np.searchsorted(np.fft.rfftfreq(FFT, 1 / RATE), (0, 250, 1000, 3000, 8000))


def acoustic_bin(samples):
    """Classify five seconds of mono floating-point PCM in [-1, 1]."""
    x = samples - np.mean(samples)
    rms = np.sqrt(np.mean(x**2))
    if rms < 1e-6:
        return -1
    frames = np.lib.stride_tricks.sliding_window_view(x, FFT)[:: FFT // 2]
    power = np.mean(np.abs(np.fft.rfft(frames * np.hanning(FFT))) ** 2, axis=0)
    band_power = [power[a:b].sum() for a, b in zip(BAND_EDGES[:-1], BAND_EDGES[1:], strict=True)]
    eps = max(power.mean() * 1e-12, 1e-30)
    flatness = np.exp(np.log(power[1:] + eps).mean()) / (power[1:].mean() + eps)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    descriptors = (
        ((0.1, 1, 10), (sum(band_power[:2]) + eps) / (sum(band_power[2:]) + eps)),
        ((0.01, 0.1, 0.5), flatness),
        ((2, 4, 8), np.max(np.abs(x)) / rms),
        ((1.25, 2, 4), np.quantile(frame_rms, 0.95) / max(np.median(frame_rms), 1e-12)),
    )
    index = int(np.argmax(band_power))
    for edges, value in descriptors:
        index = 4 * index + int(np.searchsorted(edges, value, side="right"))
    return index


@dataclass(frozen=True, slots=True)
class Window:
    path: str
    source: str
    group: str
    bin_id: int


def read_windows(manifest):
    manifest = Path(manifest).resolve()
    seen = set()
    windows = []
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "source", "group", "split"} <= set(reader.fieldnames or []):
            raise ValueError("CSV requires path, source, group and split")
        for row in reader:
            if row["split"] != "train" or not row["source"] or not row["group"]:
                raise ValueError(f"Row {reader.line_num}: expected train, source and group")
            path = (manifest.parent / row["path"]).resolve()
            name = path.relative_to(manifest.parent).as_posix()
            if name in seen or any(c in name for c in "\t\r\n"):
                raise ValueError(f"Repeated path or field separator in TSV filename: {name}")
            seen.add(name)
            with wave.open(str(path), "rb") as clip:
                if (
                    clip.getnchannels(),
                    clip.getsampwidth(),
                    clip.getframerate(),
                    clip.getnframes(),
                ) != (1, 2, RATE, SAMPLES):
                    raise ValueError(f"Expected 5 seconds of mono 16 kHz PCM16: {name}")
                pcm = np.frombuffer(clip.readframes(SAMPLES), dtype="<i2")
            if pcm.size != SAMPLES:
                raise ValueError(f"Incomplete WAV: {name}")
            windows.append(
                Window(
                    name, row["source"], row["group"], acoustic_bin(pcm.astype(np.float64) / 32768)
                )
            )
    if not windows:
        raise ValueError("Empty training manifest")
    return windows


def sampling_weights(windows, mode):
    """Return one expected multiplicity per input window, with mean one."""
    n = len(windows)
    if mode == "uniform":
        return np.ones(n)
    if mode == "source":
        keys = [w.source for w in windows]
        counts = Counter(keys)
        raw = {key: n / (len(counts) * count) for key, count in counts.items()}
    elif mode == "coverage":
        keys = [w.bin_id for w in windows]
        counts = Counter(keys)
        groups = defaultdict(set)
        for w in windows:
            groups[w.bin_id].add((w.source, w.group))
        raw = {
            key: math.sqrt(n / count) if key >= 0 and len(groups[key]) >= 3 else 1.0
            for key, count in counts.items()
        }
    else:
        raise ValueError(f"Unknown sampling mode: {mode}")
    # Keep half of the ordinary exposure; cap final expected multiplicities at four.
    low, high = 0.0, 1 / min(raw.values())
    for _ in range(64):
        scale = (low + high) / 2
        mass = sum(counts[key] * min(7.0, scale * value) for key, value in raw.items())
        if mass < n:
            low = scale
        else:
            high = scale
    weight = {key: 0.5 + 0.5 * min(7.0, high * value) for key, value in raw.items()}
    return np.array([weight[key] for key in keys])


def draw(windows, weights, seed):
    """Stochastically round each expected multiplicity on each shuffled pass."""
    order_rng = random.Random(seed)
    repeat_rng = random.Random(seed + 1)
    order = list(range(len(windows)))
    while True:
        order_rng.shuffle(order)
        for i in order:
            whole = math.floor(weights[i])
            repeats = whole + (repeat_rng.random() < weights[i] - whole)
            for _ in range(repeats):
                yield windows[i].path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with path,source,group,split")
    parser.add_argument("output", type=Path, help="Output EAT train.tsv")
    parser.add_argument("--mode", required=True, choices=("uniform", "source", "coverage"))
    parser.add_argument("--exposure", type=int, default=320_000, help="Number of WAV presentations")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.exposure <= 0:
        parser.error("--exposure must be positive")
    manifest = args.manifest.resolve()
    if args.output.resolve() == manifest:
        parser.error("output and input paths coincide")
    windows = read_windows(manifest)
    weights = sampling_weights(windows, args.mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(f".{args.output.name}.{uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(f"{manifest.parent}\n")
            for path in islice(draw(windows, weights, args.seed), args.exposure):
                stream.write(f"{path}\t{SAMPLES}\n")
        tmp.replace(args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{args.mode}: {len(windows)} train windows, {args.exposure} presentations")


if __name__ == "__main__":
    main()
