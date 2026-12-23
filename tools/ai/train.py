#!/usr/bin/env python3
"""AI 보정 CNN 학습 (엔진 결과 + 잔차 CNN). gen_samples.py 가 만든 표본(--ds 의 NAME.npz)에서 평가 크롭(ai_common.HOLD) 밖의 64px 패치로 학습하고
평가 크롭에서 루마/색차 dB 를 낸다. 화면이 바뀌는 영역은 패치 단위 (입력-정답)/노이즈 비가 중앙값 3배 이상이면 뺀다.
디테일 손실 벌점(--keepw): 정답의 미세 대역(1, 2) 신호 중 결과가 되살리지 못한 몫(sum bg^2 - sum bz*bg, MSE 단위)을 배치마다 더한다.
MSE 만으로 학습하면 불확실한 미세 디테일을 줄여(위너 수축) keep 이 엔진보다 낮아진다. 움직이는 물체 표본(o*)에는 벌점을 주지 않는다(주면 물체 질감이 정답보다 날카로워짐).
배포 가중치(src/nr_ai_weights.h) 를 만든 순서 (4코어 CPU, 메모리 약 7 GB). F = 기본 --train 목록, Y = y12,y24,y30,y40,y70,y98 (SONY), X = x22,x88,x110 (ALEXA 35),
M = m12,m28,m42,m70,m98 (ALEXA MINI), 뒤의 셋은 gen_handheld.py. 3 부터는 모두 --lr 3e-4 --keepf 40 --keept 0.8:
  1) train.py --prof PROFILE --out mse.pt                                                        # MSE 만 (32채널 10층, 6000회), 후지
  2) train.py --prof PROFILE --init mse.pt --it 3000 --lr 3e-4 --keepw 5 --out det.pt            # 디테일 벌점, 후지
  3) train.py ... --init det.pt --it 4000 --lr 3e-4 --keepw 5  --keepf 40 --keept 0.8 --train F,Y   --cams 0.6,0.4       --val y56 --out g.pt
  4) train.py ... --init g.pt   --it 2000 --lr 3e-4 --keepw 20 --keepf 40 --keept 0.8 --train F,Y   --cams 0.6,0.4       --val y56 --out h.pt
  5) train.py ... --init h.pt   --it 2500 --lr 3e-4 --keepw 20 --keepf 40 --keept 0.8 --train F,Y,X --cams 0.5,0.25,0.25 --val y56 --out k.pt
  6) train.py ... --init k.pt   --it 3000 --lr 3e-4 --keepw 20 --keepf 40 --keept 0.8 --train F,Y,X,M --cams 0.35,0.3,0.15,0.2 --val m56,y56 --out a.pt
  7) train.py ... --init a.pt   --it 3000 (6 과 같음) --keepe 0.97 --train F,Y,X,M --cams 0.3,0.4,0.15,0.15 --out d.pt
  8) train.py ... --init k.pt   --it 3000 (6 과 같음) --keepe 0.97 --gauge 0.6 --ljit 0.5 --train F,Y,X --cams 0.5,0.25,0.25 --out c.pt     # M 없이, 처음 보는 카메라에 강하게
  9) export_weights.py c.pt,d.pt src/nr_ai_weights.h --scale 0.7     # 두 모델의 가중치 평균이 각각보다 낫다 (같은 k.pt 에서 갈라졌기 때문에 평균할 수 있다)
--cams 의 순서는 카메라 글자의 이름순(f, m, x, y)이다.
1, 2 는 이 스크립트의 이전 판(표본 한 카메라)으로 돌렸다. 3 부터는 이전 배포 가중치에서 이어서 학습했다."""
import sys, os, glob, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ai_common import *
ap = argparse.ArgumentParser(); ap.add_argument('--C', type=int, default=32); ap.add_argument('--L', type=int, default=10); ap.add_argument('--it', type=int, default=6000)
ap.add_argument('--ps', type=int, default=64); ap.add_argument('--bs', type=int, default=24); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--out', default='m.pt'); ap.add_argument('--prof', required=True); ap.add_argument('--ds', default='/tmp/ai/ds')
ap.add_argument('--cams', default='', help='카메라 묶음(이름순)마다 뽑는 비율, 예: 0.5,0.5 (비우면 표본마다 같은 확률)'); ap.add_argument('--init', default=''); ap.add_argument('--keepw', type=float, default=0.0); ap.add_argument('--keepf', type=float, default=0.0, help='약한 질감 벌점 세기'); ap.add_argument('--keept', type=float, default=0.85, help='약한 질감 유지율 목표'); ap.add_argument('--keepe', type=float, default=1.0, help='윤곽 유지율 목표. 1.0 이면 벌점의 배치 잡음이 한쪽으로만 밀어 유지율이 1 을 넘고(과한 선명화) 강한 무늬의 오차가 커진다'); ap.add_argument('--faint', default='0.25,1'); ap.add_argument('--kb2', type=float, default=0.5)
ap.add_argument('--gauge', type=float, default=0.0, help='특징 흔들기: 프로파일 기준값(특징 0-2, 6-8)에 exp(U(-g, g)) 를 곱한다'); ap.add_argument('--ljit', type=float, default=0.0, help='밝기 특징에 U(-v, v) 를 더한다')
ap.add_argument('--train', default='s70,s84,s98,s104,z66,z100,pa66,pa80,pa100,pb64,pb94,pc72,pd86,o1,o2,o3,o4,o5,o6'); ap.add_argument('--val', default='s76,s90,pb76,ov76,ov90')
a = ap.parse_args(); torch.set_num_threads(4); torch.manual_seed(0); rng = np.random.default_rng(0)
prof = read_prof(a.prof)
def cam(n): return n.rstrip('0123456789')[:1] if n[0] in 'yxm' else 'f'   # 카메라 묶음: y* = SONY, x* = ALEXA 35, m* = ALEXA MINI (모두 gen_handheld.py), 나머지 = DSCF3615
def load(n):
    # x, o, gt 는 RGB float16 그대로 두고 특징은 패치마다 계산한다 (4K 표본 하나에 약 150 MB). prof/valid/hold 는 표본에 들어 있으면 그것을 쓴다
    z = np.load(os.path.join(a.ds, '%s.npz' % n)); d = dict(x=z['x'], o=z['o'], g=z['gt'], n=float(z['n']))
    d['prof'] = read_prof(str(z['prof'])) if 'prof' in z else prof
    d['valid'] = z['valid'] if 'valid' in z else None; d['hold'] = [tuple(int(v) for v in r) for r in z['hold']] if 'hold' in z else HOLD
    d['hm'] = float(z['hold_margin']) if 'hold_margin' in z else 48
    d['w'] = float((prof[0][0] / d['prof'][0][0]) ** 2)   # 손실을 기준 프로파일의 노이즈 단위로 맞춘다
    return d
def cut(d, y, x, h, w):   # 특징(5x5 평균)이 화면 전체에서 계산한 값과 같도록 2화소 넓게 자른 뒤 잘라낸다
    H, W = d['x'].shape[:2]; y0, x0, y1, x1 = max(0, y - 2), max(0, x - 2), min(H, y + h + 2), min(W, x + w + 2); s = (slice(y0, y1), slice(x0, x1)); t = (slice(y - y0, y - y0 + h), slice(x - x0, x - x0 + w))
    f, sm, oo, xo = features(d['x'][s].astype(np.float32), d['o'][s].astype(np.float32), d['prof']); return f[t], sm[t], oo[t], xo[t], rgb2ycc(d['g'][s].astype(np.float32))[t]
names = sorted(set(a.train.split(',') + a.val.split(','))); D = {}
t0 = time.time()
for n in names: D[n] = load(n)
print('loaded %d samples %.0fs' % (len(D), time.time() - t0), flush=True)
ps = a.ps; tr = a.train.split(','); keep = {}
def boxsum(m): c = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.float64); c[1:, 1:] = m.astype(np.float64).cumsum(0).cumsum(1); return c
for n in tr:   # 평가 크롭 밖의 패치. 화면이 바뀌는 곳(입력-정답 오차가 중앙값의 3배 이상)과 정답이 유효하지 않은 곳은 뺀다
    d = D[n]; H, W = d['x'].shape[:2]; yy, xx = [v.ravel() for v in np.mgrid[0:H - ps:16, 0:W - ps:16]]; A = lambda m: (lambda c: c[yy + ps, xx + ps] - c[yy, xx + ps] - c[yy + ps, xx] + c[yy, xx])(boxsum(m))
    ok = A(hold_mask(H, W, int(d['hm']), d['hold'])) == 0
    if d['valid'] is not None: ok &= A(~d['valid']) == 0
    lum = lambda q: (q[..., 0].astype(np.float32) + q[..., 1] + q[..., 2]) / S3
    g = lum(d['g']); s = d['prof'][0][0] * curve(d['prof'][1], lum(d['o']) / S3); e = A((lum(d['x']) - g) ** 2) / A(s ** 2); ok &= e < np.median(e[ok]) * 3
    act = A((g - cv2.blur(g, (9, 9))) ** 2) if d['valid'] is not None else None   # 대부분 빈 화면인 표본은 절반을 질감이 큰 위쪽 20% 에서 뽑는다
    c = np.stack([yy, xx], 1); keep[n] = (c[ok], c[ok & (act >= np.percentile(act[ok], 80))] if act is not None else c[ok])
print('kept', {n: len(v[0]) for n, v in keep.items()}, flush=True)
net = Net(a.C, a.L)
if a.init: net.load_state_dict(torch.load(a.init))
_K1 = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32) / 16   # static_eval.py 의 대역과 같은 B3 스플라인 a trous
def _blur(y, st):
    k = torch.zeros(4 * st + 1); k[::st] = _K1; n = len(k)
    y = torch.nn.functional.conv2d(torch.nn.functional.pad(y, (n // 2, n // 2, 0, 0), mode='replicate'), k.view(1, 1, 1, n))
    return torch.nn.functional.conv2d(torch.nn.functional.pad(y, (0, 0, n // 2, n // 2), mode='replicate'), k.view(1, 1, n, 1))
KS = {}   # 진행 기록용: (묶음, 부분, 대역) 별 유지율의 분자·분모 이동합
def keep_pen(z, g, x, sm, sel, w8, tag=''):
    # 디테일 손실 벌점 (루마, 대역 1 과 2, 가중 1 / kb2): 정답 대역 신호 중 결과가 되살리지 못한 몫 / 화소 수. 정답 신호의 크기는 (입력 x 정답)으로 잰다: 입력의 노이즈는 정답과 무관하므로 정답에 남은 노이즈나 정렬 흐려짐에 치우치지 않는다 (static_eval 의 keep 과 같은 정의).
    # keepf > 0 이면 약한 질감(정답의 국소 대비가 노이즈의 --faint 범위: 피부결 등. 그보다 약하면 빈 화면으로 보고 뺀다)을 따로 모은다. 한데 모으면 윤곽의 신호가 커서 약한 질감이 지워져도 벌점에 보이지 않는다
    zy, gy, xy, s = z[sel, :1], g[sel, :1], x[sel, :1], sm[sel, :1]; w8 = w8[sel]; p = 0.0; m = (slice(None), slice(None), slice(8, -8), slice(8, -8)); T = []
    for j, w in enumerate((1.0, a.kb2)):
        bz, bg, bx = [q - _blur(q, 1 << j) for q in (zy, gy, xy)]; zy, gy, xy = zy - bz, gy - bg, xy - bx
        T.append((w, bx * bg * w8, bz * bg * w8))
    if a.keepf <= 0: parts = [(a.keepw, a.keepe, 1.0)]
    else:
        b3 = gy - _blur(gy, 4); lo, hi = [float(v) for v in a.faint.split(',')]; r = _blur((g[sel, :1] - gy + b3) ** 2, 4) / s ** 2; e_ = (r >= hi * hi).float(); f = (r >= lo * lo).float() - e_   # 대역 1..3 의 국소 에너지
        parts = [(a.keepw, a.keepe, e_), (a.keepf, a.keept, f)]
    for q, (kw, tgt, mk) in enumerate(parts):
        for j, (w, e, c) in enumerate(T):
            u = KS.setdefault((tag, 'edge faint'.split()[q], j + 1), [0.0, 1e-20]); u[0] = 0.99 * u[0] + float((c.detach() * mk)[m].sum()); u[1] = 0.99 * u[1] + float((e * mk)[m].sum()); t = ((tgt * e - c) * mk)[m].sum() / (a.bs * e[m][0].numel()); p = p + kw * w * torch.relu(t)
    return p
CM = []   # 배치 원소마다 카메라 묶음, 벌점에서 빼는 표본(움직이는 물체 o*)은 None
CP = [float(v) for v in a.cams.split(',')] if a.cams else None; CG = {}
for n in tr: CG.setdefault(cam(n), []).append(n)
CK = sorted(CG); print('cameras', CG, flush=True)
opt = torch.optim.Adam(net.parameters(), lr=a.lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.it)
def batch():
    P = [[] for _ in range(5)]; V = []; CM.clear()
    for _ in range(a.bs):
        n = tr[rng.integers(len(tr))] if CP is None else (lambda L: L[rng.integers(len(L))])(CG[CK[rng.choice(len(CK), p=np.array(CP) / sum(CP))]])
        L = keep[n][int(rng.random() < 0.5)]; y, x = L[rng.integers(len(L))]; CM.append(None if n.startswith('o') else cam(n)); V.append(D[n]['w'])
        C = list(cut(D[n], y, x, ps, ps))
        if a.gauge > 0 or a.ljit > 0:   # 같은 노이즈라도 기준값(곡선이 1 인 밝기)은 카메라마다 다르다. 처음 보는 카메라에서 특징이 학습 범위를 벗어나지 않게 흔든다
            C[0] = C[0].copy(); C[0][..., [0, 1, 2, 6, 7, 8]] *= np.float32(np.exp(rng.uniform(-a.gauge, a.gauge))); C[0][..., 9] += np.float32(rng.uniform(-a.ljit, a.ljit))
        for q, v in zip(P, C): q.append(v)
    P = [torch.from_numpy(np.stack(q).astype(np.float32)).permute(0, 3, 1, 2) for q in P]
    for k in (3, 2):
        if rng.random() < 0.5: P = [z.flip(k) for z in P]
    return P + [torch.tensor(V, dtype=torch.float32).view(-1, 1, 1, 1)]
def evaluate(net):
    res = {}
    with torch.no_grad():
        for n in a.val.split(','):
            d = D[n]; ein = eo = ea = ci = co = ca = 0; nn_ = d['n']; H, W = d['x'].shape[:2]; m = 24
            for x0, y0, cw, ch in d['hold']:
                Y0, X0, Y1, X1 = max(0, y0 - 16), max(0, x0 - 16), min(H, y0 + ch + 16), min(W, x0 + cw + 16); f, sm, oy, xy, g = cut(d, Y0, X0, Y1 - Y0, X1 - X0); t = lambda q: torch.from_numpy(q).permute(2, 0, 1)[None]
                ay = oy + net(t(f), t(sm))[0].permute(1, 2, 0).numpy(); s = (slice(y0 - Y0 + m, y0 - Y0 + ch - m), slice(x0 - X0 + m, x0 - X0 + cw - m)); v = d['valid'][y0 + m:y0 + ch - m, x0 + m:x0 + cw - m] if d['valid'] is not None else np.ones((ch - 2 * m, cw - 2 * m), bool)
                if not v.any(): continue
                e = lambda z, k: float(np.sum((z[s][..., k] - g[s][..., k])[v] ** 2)) / (1 if d['valid'] is not None else v.size)
                ei = e(xy, 0); ein += ei * (1 - 1 / nn_); eo += e(oy, 0) - ei / nn_; ea += e(ay, 0) - ei / nn_
                cin = e(xy, 1) + e(xy, 2); ci += cin; co += e(oy, 1) + e(oy, 2) - cin / nn_; ca += e(ay, 1) + e(ay, 2) - cin / nn_
            res[n] = (10 * np.log10(ein / eo), 10 * np.log10(ein / ea), 10 * np.log10(ci / co), 10 * np.log10(ci / ca))
    return res
def show(res): return ' '.join('%s Y %.2f->%.2f C %.2f->%.2f' % (n, *v) for n, v in res.items())
print('init', show(evaluate(net)), flush=True)
t0 = time.time(); run = 0
for it in range(1, a.it + 1):
    F, SM, O, X, G, W8 = batch(); r = net(F, SM); mse = ((O + r - G) ** 2 * W8).mean()
    # 벌점이 있을 때만 MSE 를 화소당 세 채널 합(x3)으로 써서 벌점(화소당 루마)과 단위를 맞춘다. 벌점은 카메라 묶음마다 따로 모아, 한 카메라의 이득이 다른 카메라의 손실을 가리지 않게 한다
    loss = mse if a.keepw <= 0 else mse * 3 + sum(keep_pen(O + r, G, X, SM, torch.tensor([c == k for c in CM]), W8, k) for k in CK if k in CM)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step(); run = 0.98 * run + 0.02 * loss.item()
    if it % 200 == 0: print('it %d loss %.3e  %.0fs  keep %s' % (it, run, time.time() - t0, ' '.join('%s-%s%d %.2f' % (*k, u[0] / u[1]) for k, u in sorted(KS.items()))), flush=True)
    if it % 1000 == 0 or it == a.it: print('val', show(evaluate(net)), flush=True); torch.save(net.state_dict(), a.out)
