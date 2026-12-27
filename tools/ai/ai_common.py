"""AI 보정 CNN 공용: YCC 변환(엔진 nr_rgb2ycc 와 같은 식), 프로파일 읽기, 밝기 곡선, 평가 크롭(HOLD, DSCF3615 4K 좌표),
특징(k_ai 모드 1 과 같은 식), 망 구조(k_ai 모드 2: 3x3 합성곱 + ReLU)."""
import os, sys, subprocess, numpy as np, cv2, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from convert import read_rimg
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
def run_cli(cli, prof, frames, center, out, sets):
    """bind_cli 로 한 프레임을 렌더해 읽는다 (out 은 임시 파일). sets 에 view=8 을 넣으면 시간 필터 결과(알파 = 노이즈 배율)가 나온다"""
    r = subprocess.run([cli, '--frames', ','.join(frames), '--center-index', str(center), '--out', out, '--profile', prof, 'gamma=0', 'temporal=%d' % center] + sets, capture_output=True, text=True)
    if r.returncode: sys.exit(r.stderr[-500:])
    v = read_rimg(out, True); os.remove(out); return v
def run_nb(cli, prof, frames, center, out, sets):
    """AI 가 보는, 위치를 맞춘 앞 프레임과 뒤 프레임 (H, W, 8): RGB + 알파(0 = 없음) 두 벌"""
    return np.concatenate([run_cli(cli, prof, frames, center, out, sets + ['view=%d' % v]) for v in (9, 10)], -1)
NF = 20
def features(x, o, prof, t, nb):
    """x noisy centre RGB, o engine output RGB, t temporal filter result RGB + noise gain (bind_cli view=8), nb aligned previous and next frame (view=9, 10: RGBA each, alpha 0 = none) -> (H,W,NF) features, sigma map (H,W,3) in YCC"""
    s0, cv, cc = prof; xo, oo = rgb2ycc(x), rgb2ycc(o); L = oo[..., 0] / S3
    sm = np.stack([s0[0] * curve(cv, L), s0[1] * curve(cc, L), s0[2] * curve(cc, L)], -1).astype(np.float32); sm = np.maximum(sm, 1e-5)
    blur = np.stack([cv2.blur(oo[..., k], (5, 5), borderType=cv2.BORDER_REFLECT) for k in range(3)], -1)
    sref = np.array([s0[0], s0[1], s0[2]], np.float32)
    g = np.maximum(t[..., 3:4], 0.1); f = np.concatenate([(oo - blur) / sref, (xo - oo) / sm, sm / sref, L[..., None] * 4 - 2, (rgb2ycc(t[..., :3]) - oo) / (sm * g), g * 4 - 2] + [np.where(nb[..., i + 3:i + 4] > 0.5, np.clip((rgb2ycc(nb[..., i:i + 3]) - oo) / sm, -8, 8), 0) for i in (0, 4)], -1).astype(np.float32)
    return f, sm, oo, xo
class Net(nn.Module):
    """3단계 U-Net (전체, 1/2, 1/4 해상도): 3x3 합성곱 + ReLU, 2x2 스트라이드 합성곱으로 내려가고 2x2 전치 합성곱으로 올라오며 같은 단계의 특징을 더한다.
    한 화소가 보는 범위 약 60px, 화소당 곱셈 약 5.9만 번. 채널 수는 엔진의 NR_AI_G(24) 배수여야 한다."""
    def __init__(s, c=(24, 48, 96), n=(2, 2, 4, 2, 1), nf=NF):
        super().__init__(); a, b, k = c
        st = lambda i, o, m: nn.Sequential(*[l for j in range(m) for l in (nn.Conv2d(i if j == 0 else o, o, 3, padding=1), nn.ReLU())])
        s.e0 = st(nf, a, n[0]); s.d1 = nn.Conv2d(a, b, 2, 2); s.e1 = st(b, b, n[1]); s.d2 = nn.Conv2d(b, k, 2, 2); s.m = st(k, k, n[2])
        s.u2 = nn.ConvTranspose2d(k, b, 2, 2); s.x1 = st(b, b, n[3]); s.u1 = nn.ConvTranspose2d(b, a, 2, 2); s.x0 = st(a, a, n[4]); s.out = nn.Conv2d(a, 3, 3, padding=1)
        for m in s.modules():   # Kaiming 초기화: PyTorch 기본 초기화는 출력이 0 근처에 오래 머무는 평탄기에 자주 걸린다
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)): nn.init.kaiming_normal_(m.weight, nonlinearity='relu'); nn.init.zeros_(m.bias)
        with torch.no_grad(): s.out.weight.mul_(0.1)
    def order(s): return [q for t in (s.e0, s.d1, s.e1, s.d2, s.m, s.u2, s.x1, s.u1, s.x0, s.out) for q in t.modules() if isinstance(q, (nn.Conv2d, nn.ConvTranspose2d))]   # 엔진에서 실행하는 순서
    def forward(s, f, sm):   # f 의 크기는 4의 배수. residual in YCC units
        r = nn.functional.relu; a = s.e0(f); b = s.e1(r(s.d1(a))); c = s.m(r(s.d2(b))); b = s.x1(r(s.u2(c) + b)); return s.out(s.x0(r(s.u1(b) + a))) * sm
