import numpy as np

def mae(pred, gt):
    return float(np.mean(np.abs(pred - gt)))

def rmse(pred, gt):
    return float(np.sqrt(np.mean((pred - gt) ** 2)))

def pck(errors, threshold):
    return float((errors < threshold).mean())