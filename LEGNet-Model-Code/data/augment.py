import cv2
import numpy as np
import random

def resize_img(img, size=512)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)

def random_affine_matrix(
    max_rotate=45,
    max_translate=128,
    scale_range=(0.5, 2.0),
    stretch_range=(0.8, 1.2),
    img_size=512
)
    angle = random.uniform(-max_rotate, max_rotate)
    tx = random.uniform(-max_translate, max_translate)
    ty = random.uniform(-max_translate, max_translate)
    sx = random.uniform(scale_range[0], scale_range[1])
    sy = random.uniform(scale_range[0], scale_range[1])

    sx = random.uniform(stretch_range[0], stretch_range[1])
    sy = random.uniform(stretch_range[0], stretch_range[1])

    center = (img_size  2, img_size  2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    M[0, 0] = sx
    M[0, 1] = sy
    M[1, 0] = sx
    M[1, 1] = sy
    M[0, 2] += tx
    M[1, 2] += ty
    return M

def warp_affine(img, M, size=512)
    return cv2.warpAffine(
        img, M, (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )

def img_to_tensor(img)
    img = img.astype(np.float32)  255.0
    if img.ndim == 2
        img = img[, , None]
    img = np.transpose(img, (2, 0, 1))
    return img

def tensor_to_img(t)
    if hasattr(t, detach)
        t = t.detach().cpu().numpy()
    if t.shape[0] == 3
        t = np.transpose(t, (1, 2, 0))
    t = np.clip(t  255.0, 0, 255).astype(np.uint8)
    return t