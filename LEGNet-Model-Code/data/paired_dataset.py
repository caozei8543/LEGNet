import os
import cv2
import numpy as np
from torch.utils.data import Dataset
from .augment import resize_img, random_affine_matrix, warp_affine, img_to_tensor

class PairedRegistrationDataset(Dataset):
    def __init__(self, root, img_size=512, training=True):
        self.root = root
        self.img_size = img_size
        self.training = training
        self.pairs = self._collect_pairs()

    def _collect_pairs(self):
        src_dir = os.path.join(self.root, "source")
        tgt_dir = os.path.join(self.root, "target")
        if not os.path.exists(src_dir) or not os.path.exists(tgt_dir):
            raise FileNotFoundError(f"Dataset folders not found in {self.root}")

        files = sorted(os.listdir(src_dir))
        pairs = []
        for f in files:
            s = os.path.join(src_dir, f)
            t = os.path.join(tgt_dir, f)
            if os.path.isfile(s) and os.path.isfile(t):
                pairs.append((s, t))
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_path, tgt_path = self.pairs[idx]

        src = cv2.imread(src_path, cv2.IMREAD_COLOR)
        tgt = cv2.imread(tgt_path, cv2.IMREAD_COLOR)
        if src is None or tgt is None:
            raise ValueError(f"Failed to read images: {src_path}, {tgt_path}")

        src = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
        tgt = cv2.cvtColor(tgt, cv2.COLOR_BGR2RGB)

        src = resize_img(src, self.img_size)
        tgt = resize_img(tgt, self.img_size)

        if self.training:
            M = random_affine_matrix(img_size=self.img_size)
            src_warp = warp_affine(src, M, self.img_size)
            gt_affine = M.astype(np.float32)
            source = src_warp
        else:
            gt_affine = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
            source = src

        return {
            "source": img_to_tensor(source),
            "target": img_to_tensor(tgt),
            "gt_affine": gt_affine,
            "source_path": src_path,
            "target_path": tgt_path,
        }