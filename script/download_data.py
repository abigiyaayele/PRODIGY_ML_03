"""Save 2,500 cat and 2,500 dog photos to data_dir/train, named like the Kaggle files (cat.0.jpg, dog.0.jpg).

Run it from the main folder: python script/download_data.py
It downloads about 720 MB. If you already have the Kaggle photos in data_dir/train, you do not need it.
"""
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq

URL = "https://huggingface.co/datasets/microsoft/cats_vs_dogs/resolve/main/data/train-0000{}-of-00002.parquet"
PER_CLASS = 2500
NAMES = {0: "cat", 1: "dog"}  # the label numbers used in this dataset
DATA = Path("data_dir")

(DATA / "train").mkdir(parents=True, exist_ok=True)
saved = {"cat": 0, "dog": 0}
for part in (0, 1):
    file = DATA / f"photos-{part}.parquet"
    if not file.exists():
        print("Downloading part", part + 1, "of 2")
        urlretrieve(URL.format(part), file)
    for batch in pq.ParquetFile(file).iter_batches(batch_size=500):
        for image, label in zip(batch["image"].to_pylist(), batch["labels"].to_pylist()):
            name = NAMES[label]
            if saved[name] < PER_CLASS:
                (DATA / "train" / f"{name}.{saved[name]}.jpg").write_bytes(image["bytes"])
                saved[name] += 1
print("Saved", saved)
