#!/usr/bin/env python3
"""파이프라인 점검용 합성 데이터셋 생성 (실제 촬영 전 dry-run). 정지 장면 + 프레임마다 독립적인 밝기 의존 노이즈.
  python make_synthetic_dataset.py OUT_DIR [--size 1280x720] [--frames 40]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from convert import save_image


def vnoise(shape, sx, sy, rng):
    h, w = shape; gh, gw = int(h / sy) + 3, int(w / sx) + 3
    g = rng.random((gh, gw)).astype(np.float32)
    ys, xs = np.arange(h) / sy, np.arange(w) / sx; yi, xi = ys.astype(int), xs.astype(int); fy, fx = (ys - yi)[:, None], (xs - xi)[None, :]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a = g[yi][:, xi]; b = g[yi][:, xi + 1]; c = g[yi + 1][:, xi]; d = g[yi + 1][:, xi + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy - 0.5


def scene(kind, w, h, rng):
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]; y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    if kind == 'textured':
        v = 0.15 + 0.6 * x + 0.05 * y + 0.06 * vnoise((h, w), 3, 3, rng) + 0.08 * vnoise((h, w), 9, 9, rng) + 0.12 * vnoise((h, w), 28, 28, rng)
        v[int(h * .45):int(h * .6), :] += 0.12 * (((np.arange(w) // 10)[None, :] + (np.arange(int(h * .6) - int(h * .45)) // 10)[:, None]) % 2)
    elif kind == 'dark_folds':
        v = 0.07 + 0.04 * x + 0.012 * vnoise((h, w), 6, 40, rng) + 0.012 * vnoise((h, w), 12, 80, rng) + 0.014 * vnoise((h, w), 30, 120, rng)
        for cx, cw, ca in ((0.15, 0.015, -.008), (0.4, .04, -.005), (0.62, .025, -.012), (0.85, .05, -.004)): v += ca * np.exp(-((x - cx) / cw) ** 2)
    else:
        v = 0.3 + 0.4 * x * y + 0.02 * vnoise((h, w), 40, 40, rng)       # 평탄 하늘/벽
    v = np.clip(v, 0, 1)
    return np.stack([v * 0.95, v, v * 1.05], axis=2).astype(np.float32)


if __name__ == '__main__':
    out = sys.argv[1]; size = '1280x720'; n = 40
    for i, a in enumerate(sys.argv):
        if a == '--size': size = sys.argv[i + 1]
        if a == '--frames': n = int(sys.argv[i + 1])
    w, h = [int(v) for v in size.split('x')]; rng = np.random.default_rng(7)
    for kind, s in (('textured', 0.022), ('dark_folds', 0.0025), ('flat', 0.02)):
        clean = scene(kind, w, h, rng); d = os.path.join(out, 'synthetic_' + kind); os.makedirs(d, exist_ok=True)
        for k in range(n):
            sig = s * np.sqrt(0.3 + clean.mean(axis=2, keepdims=True) * 2.0) if kind != 'dark_folds' else s
            noisy = clean + rng.standard_normal(clean.shape).astype(np.float32) * sig
            save_image(os.path.join(d, 'frame_%04d.png' % k), noisy, bits=16)
        print('wrote', d, n, 'frames')
