"""Extract the registered Olga TRAIN features from a frozen native EAT student."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

LAYERS = (6, 9, 12)
RATE = 16_000
CONTEXT = 5


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def load_encoder(eat_dir, checkpoint, checkpoint_format):
    from src.train_eat import load_native, model_config, native_modules

    if checkpoint_format == "fairseq":
        native, _ = load_native(eat_dir, checkpoint, target_length=None, fresh_teacher=False)
        native.remove_pretraining_modules()
    else:
        archive = torch.load(checkpoint, map_location="cpu", weights_only=True)
        encoder = archive["encoder"]
        if (
            encoder["format"] != "marine_ssl_native_eat_encoder_v1"
            or encoder.get("encoder_role") != "student"
        ):
            raise ValueError("Expected a native EAT student export")
        module, _ = native_modules(eat_dir)
        recipe = encoder["native_config"]
        cfg = model_config(module, recipe, seed=recipe.get("seed", 17), target_length=None)
        cfg.skip_ema = True
        native = module.Data2VecMultiModel.build_model(cfg)
        native.remove_pretraining_modules()
        native.load_state_dict(encoder["student_state"], strict=True)
    if len(native.blocks) != 12 or native.cfg.embed_dim != 768:
        raise ValueError("Expected a 12-layer, 768-dimensional EAT-base encoder")
    return native.eval().requires_grad_(False)


def read_clip(row, path):
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        first = round(row["start_seconds"] * rate)
        end = round(row["end_seconds"] * rate)
        if not 0 <= first < end <= len(source):
            raise ValueError("Source interval falls outside the recording")
        source.seek(first)
        wave = source.read(end - first, dtype="float32", always_2d=True)[:, 0]
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        wave = resample_poly(wave, RATE // divisor, rate // divisor).astype(np.float32)
    if not np.isfinite(wave).all():
        raise ValueError("Nonfinite audio samples")
    return np.pad(wave, (0, max(0, 3200 - len(wave))))


def frame_layers(native, mel, samples):
    """Remove extra tokens, pool eight frequency patches and keep complete time patches."""
    extra = native.cfg.modalities.image.num_extra_tokens
    complete = ((samples - 400) // 160 + 1) // 16
    times = mel.shape[2] // 16
    if not 0 < complete <= times or mel.shape[3] != 128:
        raise ValueError("Invalid EAT fbank patch geometry")
    layers = {}

    def pool(patches):
        if patches.shape != (1, times * 8, native.cfg.embed_dim):
            raise ValueError("Expected time-major EAT frequency patches")
        return patches.reshape(times, 8, -1)[:complete].mean(1).cpu().numpy()

    def capture(layer):
        def hook(_module, _arguments, output):
            layers[layer] = pool(output[0][:, extra:])

        return hook

    handles = [
        native.blocks[layer - 1].register_forward_hook(capture(layer)) for layer in LAYERS[:-1]
    ]
    try:
        result = native.extract_features(
            mel, padding_mask=None, mask=False, remove_extra_tokens=True
        )
    finally:
        for handle in handles:
            handle.remove()
    layers[12] = pool(result["x"])
    return np.stack([layers[layer] for layer in LAYERS])


def pooled_clip(wave, native, mel_input, device, duration):
    """Accumulate first and second moments over frames, including unequal chunk lengths."""
    pieces = math.ceil(duration / CONTEXT)
    total = np.zeros((len(LAYERS), native.cfg.embed_dim), dtype=np.float64)
    squares = np.zeros_like(total)
    count = 0
    with torch.inference_mode():
        for piece in range(pieces):
            lo, hi = (round(len(wave) * edge / pieces) for edge in (piece, piece + 1))
            audio = torch.from_numpy(wave[lo:hi].copy()).to(device)[None]
            mel = mel_input(audio, target_length=None)
            frames = frame_layers(native, mel, hi - lo).astype(np.float64)
            total += frames.sum(axis=1)
            squares += np.square(frames).sum(axis=1)
            count += frames.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(0, squares / count - mean**2))
    return np.concatenate((mean, std), axis=1).astype(np.float32)


def extract_cache(rows, native, mel_input, directory, device, checkpoint_sha, paths):
    row_ids = [row["row_id"] for row in rows]
    if not rows or len(set(row_ids)) != len(rows) or any(row["split"] != "train" for row in rows):
        raise ValueError("The output cache requires unique registered TRAIN rows")
    if directory.exists():
        raise FileExistsError(f"Choose a new cache directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
        staged = Path(staging) / "cache"
        staged.mkdir()
        pooled_path = staged / "pooled.npy"
        pooled = np.lib.format.open_memmap(
            pooled_path, mode="w+", dtype=np.float32, shape=(len(rows), 3, 2 * native.cfg.embed_dim)
        )
        for index, row in enumerate(rows):
            path = row["path"] if paths is None else paths[row["row_id"]]
            wave = read_clip(row, path)
            duration = max(0.2, row["end_seconds"] - row["start_seconds"])
            pooled[index] = pooled_clip(wave, native, mel_input, device, duration)
        pooled.flush()
        del pooled
        manifest = {
            "row_ids": row_ids,
            "layers": list(LAYERS),
            "pooled_sha256": file_sha(pooled_path),
            "checkpoint_sha256": checkpoint_sha,
            "input_contract": "olga_min200ms_right_zero_pad_v2",
        }
        (staged / "features.json").write_text(json.dumps(manifest), encoding="utf-8")
        staged.rename(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eat-dir", required=True, type=Path, help="Pinned upstream EAT checkout")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sha256", required=True, help="Expected checkpoint digest")
    parser.add_argument("--format", choices=("fairseq", "student-export"), default="fairseq")
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument(
        "--audio-map", type=Path, help="Optional JSON mapping row IDs to local WAVs"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if file_sha(args.checkpoint) != args.sha256:
        parser.error("The checkpoint SHA-256 differs from --sha256")
    from src.train_eat import mel_input

    cohort = json.loads(args.cohort.read_text(encoding="utf-8-sig"))
    rows = [row for row in cohort["rows"] if row["split"] == "train"]
    paths = json.loads(args.audio_map.read_text(encoding="utf-8-sig")) if args.audio_map else None
    native = load_encoder(args.eat_dir, args.checkpoint, args.format).to(args.device)
    extract_cache(rows, native, mel_input, args.output, args.device, args.sha256, paths)


if __name__ == "__main__":
    main()
