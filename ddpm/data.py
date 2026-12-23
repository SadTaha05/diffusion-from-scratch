"""Fashion-MNIST: download once, check the files, load as tensors in [-1, 1]."""
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch

URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {  # MD5 sums published in the Fashion-MNIST README
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def download(root="data"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        path = root / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(URL + name, path)
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise RuntimeError(f"{path} is damaged; delete it and run again")
    return root


def load(split, root="data"):
    """Return (images, labels) for split 'train' (60,000) or 'test' (10,000)."""
    prefix = {"train": "train", "test": "t10k"}[split]
    root = download(root)
    raw = gzip.decompress((root / f"{prefix}-images-idx3-ubyte.gz").read_bytes())
    x = torch.from_numpy(np.frombuffer(raw, np.uint8, offset=16).copy()).view(-1, 1, 28, 28)
    raw = gzip.decompress((root / f"{prefix}-labels-idx1-ubyte.gz").read_bytes())
    y = torch.from_numpy(np.frombuffer(raw, np.uint8, offset=8).copy()).long()
    return x.float() / 127.5 - 1, y
