"""CPU inference using orcasound/orcahello-srkw-detector-v1 (OrcaHello RAIL).

Frontend reference: orcasound/orcahello, commit 8b27dc92a69730617713fd6da870f86b6cc5cf60.
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

import soundfile as sf
import torch
from safetensors.torch import load_file

MODEL_REVISION = "f8705749f36d65d870cc7b5d21e71802ae77059e"
MODEL_URL = (
    "https://huggingface.co/orcasound/orcahello-srkw-detector-v1/resolve/"
    f"{MODEL_REVISION}/model.safetensors"
)
MODEL_SHA256 = "a1e41e52989e1677f1e5ca5eef2a289efab50ba7da6b5826048f546f2160f89b"
DEFAULT_WEIGHTS = Path("artifacts/orcahello/model.safetensors")
SOURCE_REVISION = "8b27dc92a69730617713fd6da870f86b6cc5cf60"
SOURCE_URL = f"https://raw.githubusercontent.com/orcasound/orcahello/{SOURCE_REVISION}/"
PACKAGE = "InferenceSystem/src/model"
SOURCE_HASHES = {
    f"{PACKAGE}/__init__.py": "eb75ad93de30b55dcc88b9d532652e0a73a6f0ed3639d6f2032696259910de08",
    f"{PACKAGE}/audio_frontend.py": (
        "33e3f1bc67aa2ef1e940db5bf560defcfd6d00e4a48f54487d10f469d00aac8a"
    ),
    f"{PACKAGE}/inference.py": "4146fac0dd9c22748bec30bc102dddf062d7834dba126140450e827546cf2b66",
    f"{PACKAGE}/prediction.py": "2d68c3bfe270a610d0d6a0b6499196171e6fb68c2f96f1ea719e6b743024d392",
    f"{PACKAGE}/types.py": "be89013a1f2149bac56165224b7fab23058e53a5b6825b29f87833e4cac6d5dd",
    "InferenceSystem/model/config.yaml": (
        "7206c04a9e39ad7326abf186f378035a63dbbc33a8d12fe3e553870c1fccfeb5"
    ),
    "InferenceSystem/model/LICENSE": (
        "9ace019e74aecfc29ee1dd31f09a966ef29fd5531337dfff5f03118c4896f121"
    ),
    "LICENSE": "ee242827b3943571cc364b74a91d79d44555652b399b924ff1d0cae1040e7525",
}


def verify_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"OrcaHello SHA-256 mismatch for {path.name}")


def download_file(path, url, expected):
    if path.is_file():
        try:
            verify_file(path, expected)
            return
        except ValueError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        staged = Path(target.name)
    try:
        with urlopen(url, timeout=120) as source, staged.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024**2)
        verify_file(staged, expected)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def download_weights(path=DEFAULT_WEIGHTS):
    path = Path(path)
    root = path.parent / SOURCE_REVISION
    for name, digest in SOURCE_HASHES.items():
        download_file(root / name, SOURCE_URL + name, digest)
    download_file(path, MODEL_URL, MODEL_SHA256)
    return path


def load_runtime(root):
    for name, digest in SOURCE_HASHES.items():
        verify_file(root / name, digest)
    name = f"_orcahello_{SOURCE_REVISION}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, root / PACKAGE / "__init__.py")
        runtime = importlib.util.module_from_spec(spec)
        sys.modules[name] = runtime
        try:
            spec.loader.exec_module(runtime)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name], importlib.import_module(f"{name}.audio_frontend")


@contextmanager
def local_audio_path(source):
    if not hasattr(source, "read"):
        yield source
        return
    source.seek(0)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete_on_close=False) as local:
        shutil.copyfileobj(source, local)
        local.close()
        yield local.name


class OrcaDetector:
    """Return candidate intervals in seconds and the highest window probability in each."""

    def __init__(self, weights_path=DEFAULT_WEIGHTS):
        path = Path(weights_path)
        verify_file(path, MODEL_SHA256)
        root = path.parent / SOURCE_REVISION
        runtime, self.frontend = load_runtime(root)
        config = runtime.DetectorInferenceConfig.from_yaml(
            root / "InferenceSystem/model/config.yaml"
        )
        self.config = config.as_dict()
        self.config["model"].update(device="cpu", precision="float32")
        self.model = runtime.OrcaHelloSRKWDetectorV1(self.config).eval()
        self.model.load_state_dict(load_file(str(path), device="cpu"), strict=True)

    @torch.inference_mode()
    def detect(self, source, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        inference = self.config["inference"]
        with local_audio_path(source) as path:
            info = sf.info(path)
            if info.channels not in (1, 2):
                raise ValueError("Expected mono or stereo audio")
            duration = info.frames / info.samplerate
            if duration < inference["window_s"]:
                return []
            wave, rate = self.frontend.load_processed_waveform(path, self.config["audio"])
        if not wave.isfinite().all():
            raise ValueError("Expected finite audio samples")
        # The upstream segmenter round-trips the normalized waveform through a PCM16 WAV.
        wave = torch.clamp(torch.floor(wave * 32768), -32768, 32767) / 32768
        window = round(inference["window_s"] * rate)
        hop = round(inference["window_hop_s"] * rate)
        last = wave.shape[1] - window
        starts = list(range(0, last + 1, hop))
        if starts[-1] != last:
            starts.append(last)
        events = []
        batch_size = inference["max_batch_size"]
        for first in range(0, len(starts), batch_size):
            offsets = starts[first : first + batch_size]
            spectra = [
                self.frontend.prepare_waveform(wave[:, offset : offset + window], rate, self.config)
                for offset in offsets
            ]
            scores = self.model.predict_call(torch.stack(spectra)).tolist()
            for offset, score in zip(offsets, scores, strict=True):
                if score <= threshold:
                    continue
                start, end = offset / rate, min((offset + window) / rate, duration)
                if events and start <= events[-1]["end"]:
                    events[-1]["end"] = end
                    events[-1]["score"] = max(score, events[-1]["score"])
                else:
                    events.append({"start": start, "end": end, "score": score})
        return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download")
    download.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    detect = commands.add_parser("detect")
    detect.add_argument("wav", type=Path)
    detect.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    detect.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.command == "download":
        print(download_weights(args.weights))
    else:
        events = OrcaDetector(args.weights).detect(args.wav, args.threshold)
        print(json.dumps(events, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
