"""AI 보정 CNN 공용: YCC 변환(엔진 nr_rgb2ycc 와 같은 식), 프로파일 읽기, 밝기 곡선, 평가 크롭(HOLD, DSCF3615 4K 좌표),
특징(k_ai 모드 1 과 같은 식), 망 구조(k_ai 모드 2: 3x3 합성곱 + ReLU)."""
import numpy as np, cv2, torch, torch.nn as nn
S3, S2, S6 = np.sqrt(3), np.sqrt(2), np.sqrt(6)
def rgb2ycc(x): return np.stack([(x[..., 0] + x[..., 1] + x[..., 2]) / S3, (x[..., 0] - x[..., 2]) / S2, (x[..., 0] - 2 * x[..., 1] + x[..., 2]) / S6], -1).astype(np.float32)
def ycc2rgb(y):
    Y, A, B = y[..., 0] / S3, y[..., 1] / S2, y[..., 2] / S6
    return np.stack([Y + A + B, Y - 2 * B, Y - A + B], -1)
def read_prof(p):
    kv = {}
    for l in open(p):
        if '=' in l: k, v = l.strip().split('=', 1); kv[k] = v
    sg = np.array([float(t) for t in kv['sigma'].split()]).reshape(3, 5); cv = np.array([float(t) for t in kv['curve'].split()])
    cc = np.array([float(t) for t in kv['curveC'].split()]) if 'curveC' in kv else cv
    return np.sqrt((sg ** 2).sum(1)), cv, cc
def curve(cv, L):
    t = np.clip(L, 0, 1) * 7; i = np.minimum(6, t.astype(np.int32)); f = t - i; return cv[i] * (1 - f) + cv[i + 1] * f
HOLD = [(600, 300, 384, 384), (3400, 200, 384, 384), (3100, 1760, 384, 384), (2250, 1500, 384, 384), (2440, 100, 384, 384), (1840, 40, 1280, 1024), (200, 0, 1280, 1024)]
def hold_mask(h, w, margin=48, rects=None):
    m = np.zeros((h, w), bool)
    for x, y, cw, ch in (HOLD if rects is None else rects): m[max(0, y - margin):y + ch + margin, max(0, x - margin):x + cw + margin] = True
    return m
NF = 10
def features(x, o, prof):
    """x noisy centre RGB, o engine output RGB -> (H,W,NF) features, sigma map (H,W,3) in YCC"""
    s0, cv, cc = prof; xo, oo = rgb2ycc(x), rgb2ycc(o); L = oo[..., 0] / S3
    sm = np.stack([s0[0] * curve(cv, L), s0[1] * curve(cc, L), s0[2] * curve(cc, L)], -1).astype(np.float32); sm = np.maximum(sm, 1e-5)
    blur = np.stack([cv2.blur(oo[..., k], (5, 5), borderType=cv2.BORDER_REFLECT) for k in range(3)], -1)
    sref = np.array([s0[0], s0[1], s0[2]], np.float32)
    f = np.concatenate([(oo - blur) / sref, (xo - oo) / sm, sm / sref, L[..., None] * 4 - 2], -1).astype(np.float32)
    return f, sm, oo, xo
class Net(nn.Module):
    def __init__(s, C=16, L=10, nf=NF):
        super().__init__(); ls = [nn.Conv2d(nf, C, 3, padding=1), nn.ReLU()]
        for _ in range(L - 2): ls += [nn.Conv2d(C, C, 3, padding=1), nn.ReLU()]
        ls += [nn.Conv2d(C, 3, 3, padding=1)]; s.body = nn.Sequential(*ls)
        for m in s.body:   # Kaiming 초기화: PyTorch 기본 초기화는 출력이 0 근처에 오래 머무는 평탄기에 자주 걸린다
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, nonlinearity='relu'); nn.init.zeros_(m.bias)
        with torch.no_grad(): s.body[-1].weight.mul_(0.1)
    def forward(s, f, sm): return s.body(f) * sm   # residual in YCC units
