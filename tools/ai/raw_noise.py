#!/usr/bin/env python3
"""실제 카메라 RAW 사진 쌍(같은 장면의 저감도 사진과 고감도 사진)에서 센서 노이즈만 뽑아 gen_camera.py 가 쓸 노이즈 묶음을 만든다.
  raw_noise.py CLEAN.raw NOISY.raw OUT.npz
OUT.npz: z (int16 x1000, 베이어 색마다 한 장 [4,h,w], 분산 1 로 정규화한 노이즈), a, ba (색마다 분산 = a*신호 + a*ba). gen_camera.py 는 이 노이즈를 자기 장면의 밝기에 맞춰 다시 키운다.
두 사진의 밝기 차이는 넓은 영역의 비로 맞추고, 결이 많거나 포화됐거나 장면이 새어 나온 32x32 칸은 깨끗한 칸으로 바꿔 채운다. 깨끗한 칸이 150개보다 적으면 그만둔다.
이번에 쓴 사진: RawNIND (Brummer, De Vleeschouwer, UCLouvain Dataverse doi:10.14428/DVN/DEQCIM, CC BY-SA 4.0). 사진은 저장소에 넣지 않는다. 필요한 것: rawpy."""
import sys, numpy as np, cv2, rawpy
def raw(p):
    r = rawpy.imread(p); a = r.raw_image_visible.astype('f4'); pt = r.raw_pattern; bl = np.float32(r.black_level_per_channel); B = np.zeros_like(a)
    for i in range(2):
        for j in range(2): B[i::2, j::2] = bl[pt[i, j]]
    a = (a - B) / (float(r.white_level) - bl.mean()); H, W = [v // 64 * 64 for v in a.shape]; return a[:H, :W]
def planes(a): return np.stack([a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2]])
blur = lambda q, s: cv2.GaussianBlur(q, (0, 0), s)
def main(clean, noisy, out):
    g, n = raw(clean), raw(noisy); H, W = min(g.shape[0], n.shape[0]), min(g.shape[1], n.shape[1]); G, N = planes(g[:H, :W]), planes(n[:H, :W]); Z = np.zeros_like(N); ab = []; bad = []
    f = lambda q: blur(q.mean(0), 3); (dx, dy), _ = cv2.phaseCorrelate(np.log(np.maximum(f(G), 1e-4)), np.log(np.maximum(f(N) * G.mean() / max(N.mean(), 1e-6), 1e-4)), cv2.createHanningWindow(G.shape[:0:-1], cv2.CV_32F))
    if abs(dx) > .05 or abs(dy) > .05: M = np.float32([[1, 0, -dx], [0, 1, -dy]]); G = np.stack([cv2.warpAffine(q, M, q.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT) for q in G])
    for k in range(4):
        m = (G[k] < .8) & (N[k] < .9); x = G[k] * blur(blur(N[k], 8), 24) / np.maximum(blur(blur(G[k], 8), 24), 1e-5); r = N[k] - x; r = r - blur(r, 40)
        gr = cv2.blur(np.hypot(cv2.Sobel(x, -1, 1, 0), cv2.Sobel(x, -1, 0, 1)), (7, 7)); ok = m & (gr < np.percentile(gr, 40)); q = np.quantile(x[ok], np.linspace(0, 1, 25)); X, V = [], []
        for lo, hi in zip(q[:-1], q[1:]):
            t = ok & (x >= lo) & (x < hi)
            if t.sum() > 500: d = r[t]; X.append(x[t].mean()); V.append(np.median(abs(d - np.median(d))) ** 2 * 2.198 if np.unique(d[:2000]).size > 60 else d.var())   # 값의 종류가 적으면(어두운 곳의 양자화) 중앙값 대신 분산
        X, V = np.float64(X), np.float64(V); w = 1 / np.maximum(V, 1e-12); a, b = np.linalg.lstsq(np.stack([X, np.ones_like(X)], 1) * w[:, None], V * w, rcond=None)[0]; a = max(a, 1e-7); b = max(b, 1e-9); ab.append((a, b))
        Z[k] = r / np.sqrt(a * np.maximum(x, 0) + b); v = cv2.blur(Z[k] ** 2, (16, 16)); bad.append(cv2.dilate(((v > 1.6) | (v < .5) | (abs(cv2.blur(Z[k], (16, 16))) > .3) | ~m).astype('u1'), np.ones((9, 9))) > 0)
    B = np.any(bad, 0); bs = 32; h, w = [v // bs * bs for v in B.shape]; T = B[:h, :w].reshape(h // bs, bs, w // bs, bs).mean((1, 3)) > .02; good = np.argwhere(~T); R = np.random.default_rng(0)
    if len(good) < 150: sys.exit('깨끗한 칸이 %d개뿐이라 쓸 수 없다' % len(good))
    for y, x in np.argwhere(T): i, j = good[R.integers(len(good))]; Z[:, y * bs:y * bs + bs, x * bs:x * bs + bs] = Z[:, i * bs:i * bs + bs, j * bs:j * bs + bs]
    Z = Z[:, :h, :w]; Z /= Z.std((1, 2))[:, None, None]; np.savez(out, z=np.clip(Z * 1000, -32000, 32000).astype('i2'), ba=np.float32([b / a for a, b in ab]), a=np.float32([a for a, _ in ab]))
    print('칸 %.2f 사용, 이동 %.2f,%.2f, a %s, b/a %s' % (1 - T.mean(), dx, dy, ' '.join('%.2e' % a for a, _ in ab), ' '.join('%.4f' % (b / a) for a, b in ab)))
if __name__ == '__main__': main(*sys.argv[1:4]) if len(sys.argv) == 4 else sys.exit(__doc__)
