import csv
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

VOCAB = {letter: i for i, letter in enumerate("abcdefghijklmnopqrstuvwxyz ")}
VOCAB["<pad>"] = len(VOCAB)
VOCAB["<bos>"] = len(VOCAB)
VOCAB["<eos>"] = len(VOCAB)


def read_images(
    im_dir: Path, im_size: tuple[int, int], max_images: int | None = None
) -> tuple[np.ndarray, list[str]]:
    images = []
    names = []
    for i, path in enumerate(tqdm(im_dir.glob("*.jpg"), f"Reading {im_dir}")):
        if max_images is not None and i >= max_images:
            break

        with Image.open(path) as im:
            x = np.array(im.convert("RGB"), np.uint8)
        h, w, _ = x.shape
        x = np.pad(x, ((0, im_size[0] - h), (0, im_size[1] - w), (0, 0)), constant_values=255)
        images.append(x)
        names.append(path.name)

    return np.stack(images), names


def read_labels(csv_path: Path) -> dict[str, str]:
    with open(csv_path, "r", encoding="utf-8", newline="") as file:
        reader = iter(csv.reader(file))
        next(reader)
        labels = {
            im_name: unicodedata.normalize("NFKD", label.lower())
            .encode("ascii", "ignore")
            .decode("ascii")
            for im_name, label in tqdm(reader, f"Reading {csv_path}")
        }
    return labels


def tokenify(labels: list[str]) -> np.ndarray:
    tokens = [
        np.array(
            [VOCAB["<bos>"]]
            + [VOCAB[c] for c in label if c in VOCAB]
            + [VOCAB["<eos>"]],
            dtype=np.uint8,
        )
        for label in tqdm(labels, "Tokenification")
    ]
    size = max(len(t) for t in tokens)
    return np.stack(
        [
            np.pad(
                t, (0, size - len(t)), mode="constant", constant_values=VOCAB["<pad>"]
            )
            for t in tokens
        ]
    )


if __name__ == "__main__":
    import argparse

    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, required=True, help="Directory containing the images")
    parser.add_argument("--csv", type=Path, required=True, help="CSV with the corresponding image labels")
    parser.add_argument("--output-file", type=Path, required=True, help="Where to store the processed data")
    parser.add_argument("--max-images", type=int, default=None, help="Limit the number of images to proces, do not specify for no limit")
    args = parser.parse_args()
    # fmt: on

    images, names = read_images(args.image_dir, (72, 388), args.max_images)
    labels = read_labels(args.csv)
    labels = [labels[n] for n in names]
    labels = tokenify(labels)
    np.savez_compressed(args.output_file, images=images, labels=labels)
