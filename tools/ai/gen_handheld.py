#!/usr/bin/env python3
"""손으로 들거나 천천히 움직이는 촬영에서 학습/평가 표본 하나 만들기 (gen_samples.py 는 삼각대 촬영 전용).
센터 c 를 192px 타일로 나누고, 타일마다 앞뒤 프레임을 ECC(아핀)로 이어서 정렬해 c +- 6..22 프레임을 평균한 것이 정답이다. 평평한 타일은 정렬하지 않는다.
엔진 입력은 실제 이웃 프레임 그대로라서 실제 움직임과 가림이 들어간다. 빠르게 움직여 정렬되지 않는 곳은 valid 마스크로 뺀다.
  python tools/ai/gen_handheld.py BIND_CLI PROFILE FRAMES_DIR NAME c K [--hold x,y,w,h ...] [설정...]
FRAMES_DIR: extract_video_crops.py 의 full 크롭(fNNNN.rimg). 출력 /tmp/ai/ds/NAME.npz (x, o, gt, ga/gb = 짝/홀 묶음 정답, n, valid, prof, hold).
이름은 y12, x70, m56 처럼 (카메라 글자 y, x, m) + 센터 번호로 짓는다: train.py 가 첫 글자로 카메라를 묶는다.
PROFILE 은 전체 프레임으로 잴 것: bind_cli 에 --roi 를 같이 주면 분석도 그 구역으로 제한된다."""
import sys, os, subprocess, numpy as np, cv2
from multiprocessing.pool import ThreadPool   # fork 는 OpenCV 스레드와 함께 쓰면 멈춘다
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')]; from convert import read_rimg
from ai_common import read_prof, curve
DMIN, DMAX, T, ST, P = 6, 22, 192, 128, 40
lum = lambda q: q.astype(np.float32).mean(-1)

def ground_truth(fr, c):
    """fr: {프레임 번호: RGB}. (정답 A, 정답 B, 타일별 최소 프레임 수 지도)"""
    H, W = fr[c].shape[:2]; cv2.setNumThreads(4)
    S = {t: cv2.GaussianBlur(lum(f) * 100, (0, 0), 2.0) for t, f in fr.items()}
    small = {t: np.clip((cv2.resize(cv2.GaussianBlur(lum(fr[t]), (0, 0), 4), (W // 4, H // 4), interpolation=cv2.INTER_AREA) - 0.05) * 255 / 0.35, 0, 255).astype(np.uint8) for t in (c - 1, c, c + 1)}
    flow = {s: cv2.calcOpticalFlowFarneback(small[c], small[c + s], None, .5, 4, 31, 3, 7, 1.5, 0) * 4 for s in (1, -1)}   # 첫 이웃의 초기값
    flat = 1.35 * np.percentile([S[c][y:y + 64, x:x + 64].std() for y in range(0, H - 64, 64) for x in range(0, W - 64, 64)], 5)
    def tile(p):
        x, y = p; ref = S[c][y:y + T, x:x + T]; move = ref.std() > flat; acc = np.zeros((2, T, T, 3), np.float32); n = [0, 0]
        x0, y0 = max(0, x - P), max(0, y - P); win = (slice(y0, y + T + P), slice(x0, x + T + P))
        for sg in (1, -1):
            fx, fy = flow[sg][(y + T // 2) // 4, (x + T // 2) // 4]; A = np.float32([[1, 0, x - x0 + fx], [0, 1, y - y0 + fy]])
            for d in range(1, DMAX + 1):
                t = c + sg * d
                if t not in fr: break
                if move:
                    try: _, A = cv2.findTransformECC(ref, S[t][win], A, cv2.MOTION_AFFINE, (3, 40, 1e-5), None, 1)
                    except cv2.error: break
                    if max(abs(A[0, 2] - (x - x0)), abs(A[1, 2] - (y - y0))) > P + 20: break
                if d >= DMIN:
                    h = (d + (sg > 0)) % 2; n[h] += 1
                    acc[h] += cv2.warpAffine(fr[t][win].astype(np.float32), A, (T, T), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT) if move else fr[t][y:y + T, x:x + T]
        return x, y, acc[0] / max(n[0], 1), acc[1] / max(n[1], 1), min(n)
    ax = lambda L: sorted(set(range(0, L - T, ST)) | {L - T}); w1 = np.hanning(T + 2)[1:-1]; w = np.outer(w1, w1).astype(np.float32)[..., None]
    G = np.zeros((2, H, W, 3), np.float32); ws = np.full((H, W, 1), 1e-6, np.float32); cnt = np.full((H, W), 255, np.uint8); cv2.setNumThreads(1)
    with ThreadPool(4) as pool:
        for x, y, a, b, n in pool.imap_unordered(tile, [(x, y) for y in ax(H) for x in ax(W)]):
            s = (slice(y, y + T), slice(x, x + T)); cnt[s] = np.minimum(cnt[s], n)
            if n: G[0][s] += a * w; G[1][s] += b * w; ws[s] += w
    return G[0] / ws, G[1] / ws, cnt

def main():
    cli, prof, d, name, c, K = sys.argv[1:5] + [int(v) for v in sys.argv[5:7]]; rest = sys.argv[7:]; hold = []; sets = []
    while rest:
        v = rest.pop(0)
        if v == '--hold': hold.append([int(t) for t in rest.pop(0).split(',')])
        else: sets.append(v)
    path = lambda t: os.path.join(d, 'f%04d.rimg' % t); fr = {t: read_rimg(path(t))[..., :3].astype(np.float16) for t in range(c - DMAX, c + DMAX + 1) if os.path.exists(path(t))}
    out = '/tmp/ai/tmp/%s_o.rimg' % name; os.makedirs('/tmp/ai/tmp', exist_ok=True); os.makedirs('/tmp/ai/ds', exist_ok=True)
    r = subprocess.run([cli, '--frames', ','.join(path(t) for t in range(c - K, c + K + 1)), '--center-index', str(K), '--out', out, '--profile', prof, 'gamma=0', 'temporal=%d' % K] + sets, capture_output=True, text=True)
    if r.returncode: print(r.stderr[-500:]); sys.exit(1)
    o = read_rimg(out)[..., :3]; os.remove(out); a, b, cnt = ground_truth(fr, c); gt = (a + b) / 2
    # 유효 영역: 묶음마다 8 프레임 이상, 저주파(시그마 4) 오차가 중앙값의 4배 이하
    cv2.setNumThreads(4); lp = lambda q: cv2.GaussianBlur(q, (0, 0), 4); e = np.sqrt(lp(lp(lum(fr[c]) - lum(gt)) ** 2))
    s = curve(read_prof(prof)[1], lp(lum(gt))); e = e / np.maximum(s / np.median(s), 1)   # 노이즈가 큰 어두운 곳을 움직임으로 오인하지 않게 한다
    bad = cv2.dilate(((cnt < 8) | (e > 4 * np.median(e))).astype(np.uint8), np.ones((17, 17))) > 0
    f16 = lambda q: q.astype(np.float16)
    np.savez('/tmp/ai/ds/%s.npz' % name, x=fr[c], o=f16(o), gt=f16(gt), ga=f16(a), gb=f16(b), n=2 * float(np.median(cnt)), valid=~bad, prof=np.array(os.path.abspath(prof)), hold=np.array(hold, int).reshape(-1, 4))
    print(name, 'n %d valid %.3f' % (2 * np.median(cnt), (~bad).mean()))

if __name__ == '__main__': main()
