import cv2
import numpy as np

def tensor_to_img(t):
    if hasattr(t, "detach"):
        t = t.detach().cpu().numpy()
    if t.shape[0] == 3:
        t = np.transpose(t, (1, 2, 0))
    t = np.clip(t * 255.0, 0, 255).astype(np.uint8)
    return t

def save_rgb(path, img):
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))