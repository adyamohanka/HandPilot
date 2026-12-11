import numpy as np

def normalize(hand):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand])
    pts = pts - pts[0]
    m = np.max(np.abs(pts))
    if m > 0:
        pts = pts / m
    return pts.flatten()

def to_features(flat):
    P = np.asarray(flat).reshape(21, 3)
    iu = np.triu_indices(21, 1)
    d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)[iu]
    return d / (d.max() + 1e-9)
