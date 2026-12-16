import hashlib
import io
import json
import os
import threading
import time
import warnings
from typing import NamedTuple
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
from PIL import Image
import torch
from transformers import (GenerationConfig, TrOCRProcessor, VisionEncoderDecoderConfig,
                          VisionEncoderDecoderModel)

APP = Path(__file__).resolve().parent
TRAIN = APP.parent / "outputs/training"
WEIGHT = TRAIN / "TrOCR/best.pt"
SHA = "2664e457d2c6c5f0917507e4d77c4df562ca2732dbb74692133e9c78128dfc00"
REV = "eaacaf452b06415df8f10bb6fad3a4c11e609406"
PROCESSOR = ["merges.txt", "preprocessor_config.json", "special_tokens_map.json",
             "tokenizer_config.json", "vocab.json"]
LOCKS = {"cpu": threading.Lock(), "cuda": threading.Lock()}


def image_from(data, name):
    expected = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}.get(Path(name).suffix.lower())
    if not expected or not 0 < len(data) <= 10_000_000:
        raise ValueError()
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data), formats=[expected]) as im:
            if im.width * im.height > 20_000_000 or getattr(im, "is_animated", False):
                raise ValueError()
            im.verify()
        with Image.open(io.BytesIO(data), formats=[expected]) as im:
            return im.convert("RGB")


def digest(folder, names):
    return hashlib.sha256(b"".join((folder / n).read_bytes().replace(b"\r\n", b"\n")
                                   for n in names)).hexdigest()


def check_package():
    with WEIGHT.open("rb") as fp:
        if fp.read(42).startswith(b"version https://git-lfs"):
            raise FileNotFoundError()
        fp.seek(0)
        if hashlib.file_digest(fp, "sha256").hexdigest() != SHA:
            raise ValueError("checkpoint")
    meta = json.loads((TRAIN / "config.json").read_text("utf8"))
    if meta["revision"] != REV or meta["base"] != "microsoft/trocr-base-handwritten":
        raise ValueError("revision")
    if digest(TRAIN / "processor", PROCESSOR) != "89d062a9526d9b32f753f0b36a1d1688cca035d8e603d99102c8c7b6d4190625":
        raise ValueError("processor")
    if digest(APP, ["config.json", "generation_config.json"]) != "fa7576adc2d7078392512e652b6d0457a7fa2c1f37825cf5797dd2a11428061c":
        raise ValueError("architecture")


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class Reading(NamedTuple):
    text: str
    seconds: float
    clipped: bool
    inference_ms: float


class Reader:
    def __init__(self, target):
        self.target = target
        check_package()
        self.proc = TrOCRProcessor.from_pretrained(TRAIN / "processor", local_files_only=True, use_fast=False)
        tok = self.proc.tokenizer
        if (tok.eos_token_id, tok.pad_token_id) != (2, 1):
            raise ValueError("tokenizer")
        config = VisionEncoderDecoderConfig.from_pretrained(APP, local_files_only=True)
        # Allocate weights only once, from the memory-mapped checkpoint.
        with torch.device("meta"):
            model = VisionEncoderDecoderModel(config)
        model.generation_config = GenerationConfig.from_pretrained(APP, local_files_only=True)
        for cfg in (model.config, model.generation_config):
            cfg.decoder_start_token_id = cfg.eos_token_id = 2
            cfg.pad_token_id = 1
        state = torch.load(WEIGHT, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True, assign=True)
        # assign=True creates separate Parameter wrappers for shared decoder weights.
        model.decoder.tie_weights()
        self.model = model.eval().to(target)
        self.parameters = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def read(self, image):
        with LOCKS[self.target]:
            if self.target == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            pixels = self.proc(images=[image], return_tensors="pt").pixel_values
            pixels = pixels.to(self.target)
            if self.target == "cuda":
                torch.cuda.synchronize()
            begin = time.perf_counter()
            ids = self.model.generate(pixel_values=pixels, max_new_tokens=128,
                                      num_beams=1, do_sample=False, use_cache=True)[0].tolist()
            text = self.proc.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if self.target == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
            return Reading(text, end - start, len(ids) >= 129 and 2 not in ids[1:], (end - begin) * 1000)
