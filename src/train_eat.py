"""Continue native EAT pre-training on a fixed train.tsv from src.h04."""

import argparse
import copy
import dataclasses
import enum
import importlib
import math
import random
import sys
import types
import wave
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.nn import functional as F


def native_modules(eat_dir):
    """Load upstream from its checkout under the namespace of the public checkpoint."""
    root = Path(eat_dir).resolve(strict=True)
    for name, directory in (("EAT", root), ("EAT.utils", root / "utils")):
        if name in sys.modules:
            if list(sys.modules[name].__path__) != [str(directory)]:
                raise RuntimeError(f"{name} already imported from a different checkout")
        else:
            package = types.ModuleType(name)
            package.__path__ = [str(directory)]
            sys.modules[name] = package
    module = importlib.import_module("EAT.models.EAT_pretraining")
    mask_fn = importlib.import_module("EAT.utils.data_utils").compute_block_mask_2d
    return module, mask_fn


def model_config(native_module, recipe, seed, target_length):
    def apply(config, fields):
        types_by_name = {field.name: field.type for field in dataclasses.fields(config)}
        for key, value in fields.items():
            if key == "_name":
                continue
            old = getattr(config, key)
            if dataclasses.is_dataclass(old) and isinstance(value, Mapping):
                apply(old, value)
            elif isinstance(old, enum.Enum):
                setattr(config, key, type(old)[str(value).split(".")[-1]])
            elif isinstance(value, str) and types_by_name[key] in (float, "float"):
                setattr(config, key, float(value))
            else:
                setattr(config, key, value)

    cfg = native_module.Data2VecMultiConfig()
    apply(cfg, recipe)
    cfg.supported_modality = native_module.Modality.IMAGE
    cfg.seed = seed
    cfg.max_update = 200_000
    if target_length is not None:
        cfg.modalities.image.target_length = target_length
    cfg.modalities.image.num_alibi_heads = cfg.num_heads
    cfg.modalities.image.model_depth = cfg.depth
    return cfg


def load_native(eat_dir, checkpoint_path, seed=17, *, target_length=512, fresh_teacher=True):
    """Read an original trusted Fairseq checkpoint or the output of this module."""
    native, mask_fn = native_modules(eat_dir)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    recipe = payload["cfg"]["model"]
    if OmegaConf.is_config(recipe):
        recipe = OmegaConf.to_container(recipe, resolve=True)
    recipe = copy.deepcopy(dict(recipe))
    state = payload["model"]
    active = {
        name.split(".")[1]
        for mapping in (state, state["_ema"])
        for name in mapping
        if name.startswith("modality_encoders.")
    }
    if active != {"IMAGE"} or str(recipe["supported_modality"]).split(".")[-1] != "IMAGE":
        raise ValueError("Expected an IMAGE-only EAT pre-training checkpoint with EMA state")
    for inactive in ("text", "audio"):
        recipe["modalities"].pop(inactive, None)
    cfg = model_config(native, recipe, seed, target_length)
    model = native.Data2VecMultiModel.build_model(cfg)
    expected_teacher = model.ema.model.state_dict()
    teacher = state["_ema"]
    if teacher.keys() != expected_teacher.keys() or any(
        teacher[k].shape != expected_teacher[k].shape for k in expected_teacher
    ):
        raise ValueError("Incomplete EAT teacher in checkpoint")
    model.load_state_dict(state, strict=True)
    if fresh_teacher:
        model.ema = model.make_ema_teacher(cfg.ema_decay)
    return model, mask_fn


def mel_input(waves, target_length=512):
    """Convert an equal-length batch of 16 kHz mono waveforms into EAT input."""
    from torchaudio.compliance.kaldi import fbank

    values = []
    for x in waves.float():
        x = x - x.mean()
        mel = fbank(
            x[None],
            sample_frequency=16000,
            num_mel_bins=128,
            frame_shift=10,
            window_type="hanning",
            dither=0,
            use_energy=False,
            htk_compat=True,
        )
        length = target_length if target_length is not None else math.ceil(len(mel) / 16) * 16
        if length < len(mel):
            raise ValueError("The input exceeds the selected mel grid")
        values.append((F.pad(mel, (0, 0, 0, length - len(mel))) + 4.268) / (2 * 4.569))
    return torch.stack(values)[:, None]


def native_loss(model, mask_fn, criterion, waves):
    image = model.cfg.modalities.image
    masks = mask_fn(
        shape=(len(waves) * model.cfg.clone_batch, 32 * 8),
        img_shape=(32, 8),
        mask_prob=image.mask_prob,
        mask_length=image.mask_length,
        mask_prob_adjust=image.mask_prob_adjust,
        inverse_mask=image.inverse_mask,
        mask_dropout=image.mask_dropout,
        require_same_masks=True,
    )
    sample = {
        "id": torch.arange(len(waves), device=waves.device),
        "net_input": {"source": mel_input(waves), "precomputed_mask": masks.to(waves.device)},
    }
    use_bf16 = waves.is_cuda and torch.cuda.is_bf16_supported()
    with torch.autocast(device_type=waves.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        total, size, _ = criterion(model, sample)
    if size < 1 or not bool(torch.isfinite(total)):
        raise FloatingPointError("Invalid native EAT loss")
    return total / size


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getnframes()) != (
            1,
            16_000,
            2,
            80_000,
        ):
            raise ValueError(f"Expected mono, 16 kHz, 5 s PCM16: {path}")
        pcm = np.frombuffer(wav.readframes(80_000), dtype="<i2")
    if pcm.size != 80_000:
        raise ValueError(f"Incomplete WAV: {path}")
    return torch.from_numpy(pcm.astype(np.float32) / 32768)


def train(manifest, model, mask_fn, device):
    from fairseq.criterions.model_criterion import ModelCriterion

    with manifest.open(encoding="utf-8") as stream:
        root = Path(next(stream).strip())
        paths = []
        for line in stream:
            name, frames = line.rstrip().split("\t")
            if frames != "80000":
                raise ValueError("Train TSV must contain five-second windows")
            paths.append(root / name)
    if not paths or len(paths) % 32:
        raise ValueError("Number of presentations must be a positive multiple of 32")

    model.train().to(device)
    regular, unregularized = [], []
    for p in model.parameters():
        if p.requires_grad:
            no_decay = (
                getattr(p, "optim_overrides", {}).get("optimizer", {}).get("weight_decay_scale")
            )
            (unregularized if no_decay == 0 else regular).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": regular}, {"params": unregularized, "weight_decay": 0}],
        lr=1e-5,
        weight_decay=0.05,
        betas=(0.9, 0.95),
    )
    criterion = ModelCriterion(None, loss_weights={}, log_keys=[], can_sum=True)
    for start in range(0, len(paths), 32):
        step = start // 32 + 1
        progress = min(1.0, max(0.0, (step - 200) / (200_000 - 200)))
        rate = 1e-5 * min(1.0, step / 200) * (1.0 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for offset in range(start, start + 32, 8):
            waves = torch.stack([read_pcm(p) for p in paths[offset : offset + 8]]).to(device)
            loss = native_loss(model, mask_fn, criterion, waves) / 4
            loss.backward()
            loss_sum += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0, error_if_nonfinite=True)
        optimizer.step()
        model.set_num_updates(step)
        if step == 1 or step % 100 == 0:
            print(f"update={step} loss={loss_sum:.5f} lr={rate:.3g}", flush=True)
    return len(paths) // 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("eat_dir", type=Path, help="Local official EAT checkout")
    parser.add_argument("checkpoint", type=Path, help="Trusted native EAT pre-training checkpoint")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.output.resolve() == args.checkpoint.resolve():
        parser.error("output must differ from the input checkpoint")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model, mask_fn = load_native(args.eat_dir, args.checkpoint, args.seed)
    updates = train(args.manifest, model, mask_fn, args.device)
    recipe = dataclasses.asdict(model.cfg)
    recipe["_name"] = "data2vec_multi"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stored = args.output.with_name(f".{args.output.name}.{uuid4().hex}.tmp")
    try:
        with stored.open("xb") as stream:
            torch.save(
                {"cfg": {"model": recipe}, "model": model.state_dict(), "num_updates": updates},
                stream,
            )
        stored.replace(args.output)
    finally:
        stored.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
