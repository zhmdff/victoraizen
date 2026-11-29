"""Stage 1: blurry image -> clean label map (one color index per pixel)."""
import cv2
import numpy as np
from sklearn.cluster import KMeans


def quantize(img_bgr, k, blur_sigma):
    """Return (labels HxW, palette BGR kx3, background cluster index, Lab centers)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    pixels = lab.reshape(-1, 3).astype(np.float32)

    rng = np.random.default_rng(0)
    idx = rng.choice(len(pixels), size=min(60000, len(pixels)), replace=False)
    km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(pixels[idx])
    centers = km.cluster_centers_.astype(np.float32)

    # Blurring the distance maps puts edges at the midpoint of the blur.
    dists = np.stack(
        [np.linalg.norm(pixels - c, axis=1).reshape(h, w) for c in centers], axis=2
    )
    if blur_sigma > 0:
        dists = cv2.GaussianBlur(dists, (0, 0), blur_sigma)
    labels = np.argmin(dists, axis=2)

    palette = cv2.cvtColor(
        np.clip(centers, 0, 255).astype(np.uint8).reshape(1, -1, 3), cv2.COLOR_LAB2BGR
    ).reshape(-1, 3).astype(int)
    for i, c in enumerate(palette):
        if c.min() > 235:
            palette[i] = (255, 255, 255)
        elif c.max() < 20:
            palette[i] = (0, 0, 0)

    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    bg = int(np.bincount(border, minlength=k).argmax())
    return labels, palette, bg, centers


def _is_blend(h, a, b, centers):
    """Is color h roughly a mix of a and b (on the line between them in Lab)?"""
    ca, cb, ch = centers[a], centers[b], centers[h]
    d = cb - ca
    L2 = float(d @ d)
    if L2 < 1e-6:
        return False
    t = float((ch - ca) @ d) / L2
    perp = np.linalg.norm(ch - (ca + t * d))
    return 0.08 < t < 0.92 and perp < 0.35 * np.sqrt(L2)


def remove_halos(labels, bg, diameter, centers):
    """Remove thin 'in-between' rings that blur creates between two shapes.
    Only regions sandwiched between two colors AND whose color is a blend of
    those two are removed; real thin features are kept."""
    if diameter < 3:
        return labels
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    ring_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = labels.copy()
    unknown = np.zeros(labels.shape, bool)
    H, W = labels.shape
    for i in np.unique(labels):
        m = (labels == i).astype(np.uint8)
        opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
        thin = ((m > 0) & (opened == 0)).astype(np.uint8)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
        for j in range(1, n):
            x, y, w, h = (stats[j, cv2.CC_STAT_LEFT], stats[j, cv2.CC_STAT_TOP],
                          stats[j, cv2.CC_STAT_WIDTH], stats[j, cv2.CC_STAT_HEIGHT])
            x0, y0, x1, y1 = max(0, x - 6), max(0, y - 6), min(W, x + w + 6), min(H, y + h + 6)
            comp = (cc[y0:y1, x0:x1] == j).astype(np.uint8)
            ring = (cv2.dilate(comp, ring_ker) > 0) & (comp == 0)
            vals, cnts = np.unique(labels[y0:y1, x0:x1][ring], return_counts=True)
            keep = vals != i
            vals, cnts = vals[keep], cnts[keep]
            if len(vals) < 2:
                continue
            order = np.argsort(-cnts)
            a, b = int(vals[order[0]]), int(vals[order[1]])
            if cnts[order[1]] < 0.08 * cnts.sum():
                continue
            if _is_blend(int(i), a, b, centers):
                unknown[y0:y1, x0:x1] |= comp > 0
    if not unknown.any() or unknown.all():
        return labels
    src = unknown.astype(np.uint8)
    _, lab_ids = cv2.distanceTransformWithLabels(
        src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    lut = np.zeros(lab_ids.max() + 1, labels.dtype)
    known = ~unknown
    lut[lab_ids[known]] = labels[known]
    out[unknown] = lut[lab_ids[unknown]]
    return out


def smooth_labels(labels, k, sigma):
    """Blur each color's membership map and re-pick the winner per pixel:
    removes boundary jitter but keeps a clean partition."""
    if sigma <= 0:
        return labels
    stack = np.stack(
        [cv2.GaussianBlur((labels == i).astype(np.float32), (0, 0), sigma) for i in range(k)],
        axis=2,
    )
    return stack.argmax(axis=2)
