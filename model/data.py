"""Dataset helpers shared by train.py and evaluate.py."""

import io
import random
from pathlib import Path

from PIL import Image, ImageFilter
from torch.utils.data import Subset
from torchvision import transforms

from model.predict import MEAN, STD


def find_split_root(data_dir) -> Path:
    """Locate the folder that contains train/ valid/ test/ (handles Kaggle's layout)."""
    base = Path(data_dir)
    for cand in [base / "real_vs_fake" / "real-vs-fake", base / "real-vs-fake", base]:
        if (cand / "train").is_dir():
            return cand
    shown = sorted(p.name for p in base.iterdir())[:10] if base.is_dir() else "(folder does not exist)"
    raise FileNotFoundError(
        f"Could not find a 'train' folder under '{base}'. Expected "
        f"'{base / 'real_vs_fake' / 'real-vs-fake' / 'train'}'. Found: {shown}"
    )


def balanced_subset(dataset, n_per_class: int, seed: int = 42):
    """n_per_class images from every class (0 = keep everything)."""
    if n_per_class <= 0:
        return dataset
    rng = random.Random(seed)
    by_class = {}
    for idx, (_, label) in enumerate(dataset.samples):
        by_class.setdefault(label, []).append(idx)
    chosen = []
    for idxs in by_class.values():
        rng.shuffle(idxs)
        chosen.extend(idxs[:n_per_class])
    rng.shuffle(chosen)
    return Subset(dataset, chosen)


class RandomDegrade:
    """Simulate what happens to photos in the real world: JPEG, blur, rescaling.

    Applied to training images only, so the model does not depend on the
    pristine, uncompressed look of the dataset.
    """

    def __init__(self, p: float = 0.3):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        op = random.choice(["jpeg", "blur", "rescale"])
        if op == "jpeg":
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(30, 95))
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        if op == "blur":
            return img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.5)))
        w, h = img.size
        s = random.uniform(0.5, 0.9)
        small = img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


def build_train_transform(img_size: int, degrade_p: float = 0.3):
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        RandomDegrade(degrade_p),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
