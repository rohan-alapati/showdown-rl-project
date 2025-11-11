
import numpy as np

def first_legal(mask: np.ndarray) -> int:
    idxs = np.nonzero(mask)[0]
    return int(idxs[0]) if idxs.size else 0

def is_legal(mask: np.ndarray, action: int) -> bool:
    if action < 0 or action >= mask.size:
        return False
    return bool(mask[action])
