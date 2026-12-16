import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

from inference import WEIGHT, SHA

URL = ("https://media.githubusercontent.com/media/mhmdvatrick/"
       "analisis-perbandingan-mode-crnn-dan-trocr-pada-catatan-kuliah-berbahasa-indonesia/"
       "5cbfe22ee789c5f8dd0c92765c39fbecab01fe9d/outputs/training/TrOCR/best.pt")
SIZE = 1335848397


def ensure_checkpoint():
    if WEIGHT.exists() and WEIGHT.stat().st_size == SIZE:
        with WEIGHT.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == SHA:
                return
    WEIGHT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WEIGHT.parent) as folder:
        part = Path(folder) / "weights"
        digest = hashlib.sha256()
        with urlopen(URL, timeout=90) as response, part.open("wb") as f:
            while chunk := response.read(1024 * 1024):
                if f.tell() + len(chunk) > SIZE:
                    raise ValueError("size")
                digest.update(chunk)
                f.write(chunk)
        if digest.hexdigest() != SHA:
            raise ValueError("checksum")
        part.replace(WEIGHT)
