"""Download only the pinned Bottle_finder checkpoint, on explicit request."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

COMMIT = "474769027c68687bcfa780658930692a8a5239ea"
BASE = "https://raw.githubusercontent.com/marcelomirandagonzales/Bottle_finder/"
SIZE = 52047297
BLOB = "e3d80285187ce9a35564c5a386a4341a6a1263ed"
DEFAULT = Path(__file__).resolve().parent / "Bottle_finder" / "bottle_weights.pt"


def verify(path):
    if not path.is_file():
        raise FileNotFoundError("Missing weights. Run python fetch_weights.py or supply --weights PATH.")
    digest = hashlib.sha1(b"blob %d\0" % SIZE)
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024*1024), b""):
            digest.update(block)
    if path.stat().st_size != SIZE or digest.hexdigest() != BLOB:
        raise ValueError("Checkpoint does not match the pinned upstream Git blob.")
    return path


def download():
    if DEFAULT.exists():
        return verify(DEFAULT)
    with tempfile.NamedTemporaryFile(dir=DEFAULT.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urlopen(BASE+COMMIT+"/bottle_weights.pt", timeout=45) as response, partial.open("wb") as out:
            for chunk in iter(lambda: response.read(1024*1024), b""):
                if out.tell()+len(chunk) > SIZE:
                    raise ValueError("Download exceeded the expected size.")
                out.write(chunk)
        verify(partial)
        os.link(partial, DEFAULT)
        return DEFAULT
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        print("Verified Git blob:", download())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Checkpoint error: {exc}\n")
