#!/usr/bin/env python3
"""AI 보정 CNN 학습 (엔진 결과 + 잔차 CNN). gen_samples.py 가 만든 표본(--ds 의 NAME.npz)에서 평가 크롭(ai_common.HOLD) 밖의 64px 패치로 학습하고
평가 크롭에서 루마/색차 dB 를 낸다. 화면이 바뀌는 영역은 패치 단위 (입력-정답)/노이즈 비가 중앙값 3배 이상이면 뺀다.
디테일 손실 벌점(--keepw): 정답의 미세 대역(1, 2) 신호 중 결과가 되살리지 못한 몫(sum bg^2 - sum bz*bg, MSE 단위)을 배치마다 더한다.
MSE 만으로 학습하면 불확실한 미세 디테일을 줄여(위너 수축) keep 이 엔진보다 낮아진다. 움직이는 물체 표본(o*)에는 벌점을 주지 않는다(주면 물체 질감이 정답보다 날카로워짐).
배포 가중치(src/nr_ai_weights.h) = 두 단계, 4코어 CPU 약 20분 + 7분, 메모리 약 9 GB:
  python tools/ai/train.py --prof PROFILE --out mse.pt                                   # 1단계: MSE 만 (32채널 10층, 6000회, 기본 표본 목록)
  python tools/ai/train.py --prof PROFILE --init mse.pt --it 3000 --lr 3e-4 --keepw 5 --out model.pt   # 2단계: 디테일 벌점
  python tools/ai/export_weights.py model.pt src/nr_ai_weights.h"""
import sys, os, glob, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ai_common import *
ap = argparse.ArgumentParser(); ap.add_argument('--C', type=int, default=32); ap.add_argument('--L', type=int, default=10); ap.add_argument('--it', type=int, default=6000)
ap.add_argument('--ps', type=int, default=64); ap.add_argument('--bs', type=int, default=24); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--out', default='m.pt'); ap.add_argument('--prof', required=True); ap.add_argument('--ds', default='/tmp/ai/ds')
ap.add_argument('--init', default=''); ap.add_argument('--keepw', type=float, default=0.0); ap.add_argument('--kb2', type=float, default=0.5)
ap.add_argument('--train', default='s70,s84,s98,s104,z66,z100,pa66,pa80,pa100,pb64,pb94,pc72,pd86,o1,o2,o3,o4,o5,o6'); ap.add_argument('--val', default='s76,s90,pb76,ov76,ov90')
a = ap.parse_args(); torch.set_num_threads(4); torch.manual_seed(0); rng = np.random.default_rng(0)
prof = read_prof(a.prof)
def load(n):
    d = np.load(os.path.join(a.ds, '%s.npz' % n)); x, o, gt = d['x'].astype(np.float32), d['o'].astype(np.float32), d['gt'].astype(np.float32)
    f, sm, oo, xo = features(x, o, prof); return dict(f=f.astype(np.float16), sm=sm.astype(np.float16), oo=oo.astype(np.float16), xo=xo.astype(np.float16), g=rgb2ycc(gt).astype(np.float16), n=int(d['n']))
names = sorted(set(a.train.split(',') + a.val.split(','))); D = {}
t0 = time.time()
for n in names: D[n] = load(n)
print('loaded %d samples %.0fs' % (len(D), time.time() - t0), flush=True)
H, W = D[names[0]]['f'].shape[:2]; hm = hold_mask(H, W); ps = a.ps
# candidate patch corners fully outside held-out area
import cv2
cand = []
for y in range(0, H - ps, 16):
    for x in range(0, W - ps, 16):
        if not hm[y:y + ps, x:x + ps].any(): cand.append((y, x))
cand = np.array(cand); print('candidates', len(cand), flush=True)
# reject non-stationary patches (screen changes etc.): input error vs GT far above the median for that sample
tr = a.train.split(','); keep = {}
for n in tr:
    d = D[n]; e = np.array([float(np.mean((d['xo'][y:y + ps, x:x + ps, 0].astype(np.float32) - d['g'][y:y + ps, x:x + ps, 0]) ** 2) / np.mean(d['sm'][y:y + ps, x:x + ps, 0].astype(np.float32) ** 2)) for y, x in cand])
    keep[n] = cand[e < np.median(e) * 3]
print('kept', {n: len(v) for n, v in keep.items()}, flush=True)
net = Net(a.C, a.L)
if a.init: net.load_state_dict(torch.load(a.init))
_K1 = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32) / 16   # static_eval.py 의 대역과 같은 B3 스플라인 a trous
def _blur(y, st):
    k = torch.zeros(4 * st + 1); k[::st] = _K1; n = len(k)
    y = torch.nn.functional.conv2d(torch.nn.functional.pad(y, (n // 2, n // 2, 0, 0), mode='replicate'), k.view(1, 1, 1, n))
    return torch.nn.functional.conv2d(torch.nn.functional.pad(y, (0, 0, n // 2, n // 2), mode='replicate'), k.view(1, 1, n, 1))
def keep_pen(z, g, sel):
    # 디테일 손실 벌점 (루마, 대역 1 과 2, 가중 1 / kb2): 정답 대역 신호 중 결과가 되살리지 못한 몫 / 화소 수
    zy, gy = z[sel, :1], g[sel, :1]; p = 0.0; m = (slice(None), slice(None), slice(8, -8), slice(8, -8))
    for j, w in enumerate((1.0, a.kb2)):
        bz, bg = zy - _blur(zy, 1 << j), gy - _blur(gy, 1 << j); zy, gy = zy - bz, gy - bg
        p = p + w * torch.relu((bg[m] ** 2).sum() - (bz[m] * bg[m]).sum()) / bg[m].numel()
    return p
PM = []   # 배치 원소마다 벌점 적용 여부 (움직이는 물체 표본 o* 은 제외)
opt = torch.optim.Adam(net.parameters(), lr=a.lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.it)
def batch():
    F, SM, O, G = [], [], [], []; PM.clear()
    for _ in range(a.bs):
        n = tr[rng.integers(len(tr))]; PM.append(not n.startswith('o')); d = D[n]; y, x = keep[n][rng.integers(len(keep[n]))]
        sl = (slice(y, y + ps), slice(x, x + ps)); F.append(d['f'][sl]); SM.append(d['sm'][sl]); O.append(d['oo'][sl]); G.append(d['g'][sl])
    t = lambda L: torch.from_numpy(np.stack(L).astype(np.float32)).permute(0, 3, 1, 2)
    F, SM, O, G = t(F), t(SM), t(O), t(G)
    if rng.random() < 0.5: F, SM, O, G = [z.flip(3) for z in (F, SM, O, G)]
    if rng.random() < 0.5: F, SM, O, G = [z.flip(2) for z in (F, SM, O, G)]
    return F, SM, O, G
def evaluate(net):
    res = {}
    with torch.no_grad():
        for n in a.val.split(','):
            d = D[n]; ein = eo = ea = 0; ci = co = ca = 0
            for x0, y0, cw, ch in HOLD[:5] + [(1840, 40, 1280, 1024), (200, 0, 1280, 1024)]:
                m = 24; sl = (slice(y0 - 16 if y0 >= 16 else 0, y0 + ch + 16), slice(x0 - 16, x0 + cw + 16))
                f = torch.from_numpy(d['f'][sl].astype(np.float32)).permute(2, 0, 1)[None]; sm = torch.from_numpy(d['sm'][sl].astype(np.float32)).permute(2, 0, 1)[None]
                r = net(f, sm)[0].permute(1, 2, 0).numpy(); oy = d['oo'][sl].astype(np.float32); ay = oy + r; g = d['g'][sl].astype(np.float32); xy = d['xo'][sl].astype(np.float32)
                oy, ay, g, xy = [z[16 + m:-16 - m, 16 + m:-16 - m] if y0 >= 16 else z[m:-16 - m, 16 + m:-16 - m] for z in (oy, ay, g, xy)]
                nn_ = d['n']; e = lambda z, k: float(np.mean((z[..., k] - g[..., k]) ** 2))
                ei = e(xy, 0); ein += ei * (1 - 1 / nn_); eo += e(oy, 0) - ei / nn_; ea += e(ay, 0) - ei / nn_
                cin = e(xy, 1) + e(xy, 2); ci += cin; co += e(oy, 1) + e(oy, 2) - cin / nn_; ca += e(ay, 1) + e(ay, 2) - cin / nn_
            res[n] = (10 * np.log10(ein / eo), 10 * np.log10(ein / ea), 10 * np.log10(ci / co), 10 * np.log10(ci / ca))
    return res
def show(res): return ' '.join('%s Y %.2f->%.2f C %.2f->%.2f' % (n, *v) for n, v in res.items())
print('init', show(evaluate(net)), flush=True)
t0 = time.time(); run = 0
for it in range(1, a.it + 1):
    F, SM, O, G = batch(); r = net(F, SM); mse = ((O + r - G) ** 2).mean()
    # 벌점이 있을 때만 MSE 를 화소당 세 채널 합(x3)으로 써서 벌점(화소당 루마)과 단위를 맞춘다. 벌점이 없으면 1단계 손실은 예전과 같다
    loss = mse if a.keepw <= 0 else mse * 3 + a.keepw * keep_pen(O + r, G, torch.tensor(PM))
    opt.zero_grad(); loss.backward(); opt.step(); sched.step(); run = 0.98 * run + 0.02 * loss.item()
    if it % 200 == 0: print('it %d loss %.3e  %.0fs' % (it, run, time.time() - t0), flush=True)
    if it % 1000 == 0 or it == a.it: print('val', show(evaluate(net)), flush=True); torch.save(net.state_dict(), a.out)
