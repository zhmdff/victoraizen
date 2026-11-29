"""Optional PNG export: rasterize our own M/L/C/Z paths at any resolution."""
import re

import cv2
import numpy as np


def parse_path(d):
    toks = re.findall(r"[MLCZ]|-?\d+\.?\d*(?:e-?\d+)?", d)
    polys, cur, i, cmd, pos = [], [], 0, None, np.zeros(2)
    while i < len(toks):
        t = toks[i]
        if t in "MLCZ":
            cmd = t
            i += 1
            if t == "Z":
                if cur:
                    polys.append(np.array(cur))
                cur = []
                continue
        if cmd == "M":
            if cur:
                polys.append(np.array(cur))
            pos = np.array([float(toks[i]), float(toks[i + 1])])
            cur = [pos]
            i += 2
            cmd = "L"
        elif cmd == "L":
            pos = np.array([float(toks[i]), float(toks[i + 1])])
            cur.append(pos)
            i += 2
        elif cmd == "C":
            c1 = np.array([float(toks[i]), float(toks[i + 1])])
            c2 = np.array([float(toks[i + 2]), float(toks[i + 3])])
            e = np.array([float(toks[i + 4]), float(toks[i + 5])])
            for tt in np.linspace(0, 1, 41)[1:]:
                cur.append((1 - tt) ** 3 * pos + 3 * (1 - tt) ** 2 * tt * c1
                           + 3 * (1 - tt) * tt ** 2 * c2 + tt ** 3 * e)
            pos = e
            i += 6
        else:
            i += 1
    if cur:
        polys.append(np.array(cur))
    return polys


def render_png(layers, bg_bgr, vb_w, vb_h, out_w, out_h, path):
    ss = 4 if max(out_w, out_h) <= 2000 else (2 if max(out_w, out_h) <= 6000 else 1)
    big_w, big_h = out_w * ss, out_h * ss
    sx, sy = big_w / vb_w, big_h / vb_h

    if bg_bgr is None:
        alpha = np.zeros((out_h, out_w), np.float32)
        prem = np.zeros((out_h, out_w, 3), np.float32)
    else:
        alpha = np.ones((out_h, out_w), np.float32)
        prem = np.tile(np.array(bg_bgr, np.float32), (out_h, out_w, 1))

    for _, color_hex, d, sw in layers:
        cov = np.zeros((big_h, big_w), np.uint8)
        stroke = np.zeros((big_h, big_w), np.uint8) if sw > 0 else None
        for poly in parse_path(d):  # XOR = even-odd fill
            tmp = np.zeros((big_h, big_w), np.uint8)
            q = np.round(poly * [sx, sy] * 16).astype(np.int32)
            cv2.fillPoly(tmp, [q], 1, lineType=cv2.LINE_8, shift=4)
            cov ^= tmp
            if stroke is not None:
                cv2.polylines(stroke, [q], True, 1, thickness=max(1, int(round(sw * sx))),
                              lineType=cv2.LINE_8, shift=4)
        if stroke is not None:
            cov |= stroke
        cov_f = cv2.resize(cov.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_AREA) \
            if ss > 1 else cov.astype(np.float32)
        r, g, b = (int(color_hex[i:i + 2], 16) for i in (1, 3, 5))
        col = np.array([b, g, r], np.float32)
        prem = prem * (1 - cov_f[..., None]) + col * cov_f[..., None]
        alpha = alpha * (1 - cov_f) + cov_f

    rgb = np.where(alpha[..., None] > 1e-6, prem / np.maximum(alpha[..., None], 1e-6), 0)
    out = np.dstack([np.clip(rgb, 0, 255), np.clip(alpha * 255, 0, 255)]).astype(np.uint8)
    if bg_bgr is not None:
        out = out[:, :, :3]
    cv2.imwrite(path, out)
