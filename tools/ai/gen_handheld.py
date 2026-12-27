#!/usr/bin/env python3
"""손으로 들거나 천천히 움직이는 촬영에서 학습/평가 표본 하나 만들기 (gen_samples.py 는 삼각대 촬영 전용).
센터 c 를 192px 타일로 나누고, 타일마다 앞뒤 프레임을 ECC(아핀)로 이어서 정렬해 c +- 6..22 프레임을 평균한 것이 정답이다. 평평한 타일은 정렬하지 않는다.
엔진 입력은 실제 이웃 프레임 그대로라서 실제 움직임과 가림이 들어간다. 빠르게 움직여 정렬되지 않는 곳은 valid 마스크로 뺀다.
  python tools/ai/gen_handheld.py BIND_CLI PROFILE FRAMES_DIR NAME c K [--hold x,y,w,h ...] [--track 3,9,128,0.5] [설정...]
--track 가까운 프레임, 먼 프레임, 타일, 결 상관 하한: 피사체가 많이 움직이는 촬영용. 짧은 구간만 쓰고, 결만 남긴 영상으로 한 번 더 정렬하고, 그래도 흐려진 곳은 valid 에서 뺀다
(RED DRAGON: 기본값으로는 움직이는 얼굴의 피부결이 정답에서 사라졌다).
FRAMES_DIR: extract_video_crops.py 의 full 크롭(fNNNN.rimg). 출력 /tmp/ai/ds/NAME.npz (x, o, t = 시간 필터 결과 + 노이즈 배율, nb = 위치를 맞춘 앞/뒤 프레임, gt, ga/gb = 짝/홀 묶음 정답, n, valid, prof, hold).
이름은 y12, x70, m56 처럼 (카메라 글자 y, x, m) + 센터 번호로 짓는다: train.py 가 첫 글자로 카메라를 묶는다.
PROFILE 은 전체 프레임으로 잴 것: bind_cli 에 --roi 를 같이 주면 분석도 그 구역으로 제한된다."""
import sys, os, subprocess, numpy as np, cv2
from multiprocessing.pool import ThreadPool   # fork 는 OpenCV 스레드와 함께 쓰면 멈춘다
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')]; from convert import read_rimg; from static_eval import bands
from ai_common import read_prof, curve, run_cli, run_nb
P = 40
lum = lambda q: q.astype(np.float32).mean(-1)

def ground_truth(fr, c, DMIN=6, DMAX=22, T=192, fine=0.0):
    """fr: {프레임 번호: RGB}. (정답 A, 정답 B, 타일별 최소 프레임 수 지도)"""
    ST = T * 2 // 3; H, W = fr[c].shape[:2]; cv2.setNumThreads(4)
    S = {t: cv2.GaussianBlur(lum(f) * 100, (0, 0), 2.0) for t, f in fr.items()}
    HP = {t: S[t] - cv2.GaussianBlur(S[t], (0, 0), 8) for t in fr} if fine else None
    small = {t: np.clip((cv2.resize(cv2.GaussianBlur(lum(fr[t]), (0, 0), 4), (W // 4, H // 4), interpolation=cv2.INTER_AREA) - 0.05) * 255 / 0.35, 0, 255).astype(np.uint8) for t in (c - 1, c, c + 1)}
    flow = {s: cv2.calcOpticalFlowFarneback(small[c], small[c + s], None, .5, 4, 31, 3, 7, 1.5, 0) * 4 for s in (1, -1)}   # 첫 이웃의 초기값
    flat = 1.35 * np.percentile([S[c][y:y + 64, x:x + 64].std() for y in range(0, H - 64, 64) for x in range(0, W - 64, 64)], 5)
    def tile(p):
        x, y = p; ref = S[c][y:y + T, x:x + T]; move = ref.std() > flat; acc = np.zeros((2, T, T, 3), np.float32); n = [0, 0]
        for sg in (1, -1):
            fx, fy = flow[sg][(y + T // 2) // 4, (x + T // 2) // 4]; A = np.float32([[1, 0, x + fx], [0, 1, y + fy]])   # 타일 좌표 -> 프레임 좌표
            for d in range(1, DMAX + 1):
                t = c + sg * d
                if t not in fr: break
                if move:   # 창(타일 + 여유 P)은 앞 프레임에서 찾은 위치를 따라간다
                    if not (-P <= A[0, 2] <= W - T + P and -P <= A[1, 2] <= H - T + P): break
                    x0, y0 = int(np.clip(round(A[0, 2]) - P, 0, W - T)), int(np.clip(round(A[1, 2]) - P, 0, H - T)); win = (slice(y0, y0 + T + 2 * P), slice(x0, x0 + T + 2 * P)); o = np.float32([[0, 0, x0], [0, 0, y0]])
                    try:
                        _, B = cv2.findTransformECC(ref, S[t][win], A - o, cv2.MOTION_AFFINE, (3, 40, 1e-5), None, 1)
                        if fine: cc, B = cv2.findTransformECC(HP[c][y:y + T, x:x + T], HP[t][win], B, cv2.MOTION_AFFINE, (3, 40, 1e-5), None, 1)   # 조명·그늘 변화에 끌리지 않게 결만 남긴 영상으로 다시 맞춘다
                    except cv2.error: break
                    if max(abs(B[0, 2] + x0 - A[0, 2]), abs(B[1, 2] + y0 - A[1, 2])) > P: break
                    A = B + o
                    if fine and cc < fine: break
                    if not (-8 <= A[0, 2] <= W - T + 8 and -8 <= A[1, 2] <= H - T + 8): break
                if d >= DMIN:
                    h = (d + (sg > 0)) % 2; n[h] += 1
                    acc[h] += cv2.warpAffine(fr[t][win].astype(np.float32), B, (T, T), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT) if move else fr[t][y:y + T, x:x + T]
        return x, y, acc[0] / max(n[0], 1), acc[1] / max(n[1], 1), min(n)
    ax = lambda L: sorted(set(range(0, L - T, ST)) | {L - T}); w1 = np.hanning(T + 2)[1:-1]; w = np.outer(w1, w1).astype(np.float32)[..., None]
    G = np.zeros((2, H, W, 3), np.float32); ws = np.full((H, W, 1), 1e-6, np.float32); cnt = np.full((H, W), 255, np.uint8); cv2.setNumThreads(1)
    with ThreadPool(4) as pool:
        for x, y, a, b, n in pool.imap_unordered(tile, [(x, y) for y in ax(H) for x in ax(W)]):
            s = (slice(y, y + T), slice(x, x + T)); cnt[s] = np.minimum(cnt[s], n)
            if n: G[0][s] += a * w; G[1][s] += b * w; ws[s] += w
    return G[0] / ws, G[1] / ws, cnt

def main():
    cli, prof, d, name, c, K = sys.argv[1:5] + [int(v) for v in sys.argv[5:7]]; rest = sys.argv[7:]; hold = []; sets = []; track = None
    while rest:
        v = rest.pop(0)
        if v == '--hold': hold.append([int(t) for t in rest.pop(0).split(',')])
        elif v == '--track': track = rest.pop(0).split(',')
        else: sets.append(v)
    path = lambda t: os.path.join(d, 'f%04d.rimg' % t); fr = {t: read_rimg(path(t))[..., :3].astype(np.float16) for t in range(c - 22, c + 23) if os.path.exists(path(t))}
    out = '/tmp/ai/tmp/%s_o.rimg' % name; os.makedirs('/tmp/ai/tmp', exist_ok=True); os.makedirs('/tmp/ai/ds', exist_ok=True)
    frames = [path(t) for t in range(c - K, c + K + 1)]; o = run_cli(cli, prof, frames, K, out, sets)[..., :3]; tm = run_cli(cli, prof, frames, K, out, sets + ['view=8']); nb = run_nb(cli, prof, frames, K, out, sets); a, b, cnt = ground_truth(fr, c, int(track[0]), int(track[1]), int(track[2]), float(track[3])) if track else ground_truth(fr, c); gt = (a + b) / 2
    # 유효 영역: 묶음마다 8 프레임 이상, 저주파(시그마 4) 오차가 중앙값의 4배 이하
    cv2.setNumThreads(4); lp = lambda q: cv2.GaussianBlur(q, (0, 0), 4); e = np.sqrt(lp(lp(lum(fr[c]) - lum(gt)) ** 2))
    s = curve(read_prof(prof)[1], lp(lum(gt))); e = e / np.maximum(s / np.median(s), 1)   # 노이즈가 큰 어두운 곳을 움직임으로 오인하지 않게 한다
    blur = 0
    if track:   # 정답이 흐려진 곳을 뺀다: 짝/홀 정답의 곱(정답 신호)이 입력과 정답의 곱(참 신호)보다 12% 넘게 작은 97px 창. 신호가 노이즈보다 훨씬 약하면 판정하지 않는다
        bx, ba, bb = [bands(lum(q))[:2] for q in (fr[c], a, b)]; m = lambda q: cv2.boxFilter(q, -1, (97, 97)); nz = [m((x_ - (p_ + q_) / 2) ** 2) for x_, p_, q_ in zip(bx, ba, bb)]
        blur = np.any([(m(p_ * q_) < 0.88 * m(x_ * (p_ + q_) / 2)) & (m(x_ * (p_ + q_) / 2) > 0.15 * n_) for x_, p_, q_, n_ in zip(bx, ba, bb, nz)], 0)
    bad = cv2.dilate(((cnt < (4 if track else 8)) | (blur > 0) | (e > 4 * np.median(e))).astype(np.uint8), np.ones((17, 17))) > 0
    f16 = lambda q: q.astype(np.float16)
    np.savez('/tmp/ai/ds/%s.npz' % name, x=fr[c], o=f16(o), t=f16(tm), nb=f16(nb), gt=f16(gt), ga=f16(a), gb=f16(b), n=2 * float(np.median(cnt[~bad])), valid=~bad, prof=np.array(os.path.abspath(prof)), hold=np.array(hold, int).reshape(-1, 4))
    print(name, 'n %d valid %.3f' % (2 * np.median(cnt[~bad]), (~bad).mean()))

if __name__ == '__main__': main()
