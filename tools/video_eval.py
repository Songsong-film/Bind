#!/usr/bin/env python3
"""정답 없는 실촬영 영상(움직이는 장면)용 시간 필터 평가. tools/extract_video_crops.py 로 만든 크롭 폴더를 쓴다.

원리 (Noise2Noise 식 검증): 처리에 쓰지 않은 '홀드아웃' 프레임 r(센터 u 의 바로 다음 고유 프레임)은 같은 신호 + 독립인 노이즈다.
광류로 r 을 센터에 맞춘 뒤(정렬이 잘 된 화소만 마스크로 사용) 출력과 비교하면
   E|out - r'|^2 = E|out - 정답|^2 + (r 의 노이즈 분산) + (정렬 오차)
이므로 방법끼리의 순위는 정답 없이도 믿을 수 있다. (노이즈 분산 바닥은 방법과 무관한 상수)
  mse_in/mse_out : 홀드아웃 대비 평균제곱오차 (x1e-6). dB 값은 10log10(mse_in/mse_out) - 홀드아웃의 노이즈 분산과 정렬 오차가 바닥으로 섞여 실제 개선보다 작게 나온다. 방법끼리의 비교(mse_out 차이)에만 쓴다.
  keepN         : 대역 N(1 가는 디테일 ... 3 큰 구조) 신호 보존율 <out_N, r_N>/<in_N, r_N>. 1.0 = 손상 없음. (독립 노이즈는 상쇄되어 노이즈량과 무관)
  ratio         : 출력의 고주파(대역1) 에너지 / 입력의 고주파 에너지 (노이즈가 줄면 낮아진다. keep 이 같으면 낮을수록 좋음)
사용:
  python video_eval.py --dir /tmp/clip --crop face --centers 30,60,90 --cli ./bind_cli [--timeline unique|raw] [--k 3] [key=value ...]
옵션: --timeline raw 는 복제 프레임까지 창에 넣는다(24p->29.97 소스를 Resolve 가 그대로 읽는 상황). --png-dir 로 비교 이미지 저장.
필요: numpy, opencv-python(headless 가능), 그리고 bind_cli."""
import argparse, csv, os, re, subprocess, sys, tempfile
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import read_rimg, save_image

K1 = np.array([1, 4, 6, 4, 1], np.float32) / 16
YW = np.array([0.2126, 0.7152, 0.0722], np.float32)


def luma(rgb): return rgb @ YW


def _conv(img, st, axis):
    out = np.zeros_like(img); n = img.shape[axis]
    for i, w in enumerate(K1): out += w * np.take(img, np.clip(np.arange(n) + (i - 2) * st, 0, n - 1), axis=axis)
    return out


def bands(y, levels=3):
    cur, out = y, []
    for j in range(levels):
        nx = _conv(_conv(cur, 1 << j, 0), 1 << j, 1); out.append(cur - nx); cur = nx
    return out


def load_groups(d):
    """frames.csv -> (gid, members): gid[프레임 번호] = 고유 프레임 그룹 번호, members[그룹] = 프레임 번호들. 프레임 번호는 extract_video_crops.py 의 --start 를 더한 파일 번호다."""
    rows = list(csv.DictReader(open(os.path.join(d, 'frames.csv')))); gid = {}; g = -1; members = {}
    for r in rows:
        i = int(r['index'])
        if not int(r['dup_of_prev']): g += 1
        gid[i] = g; members.setdefault(g, []).append(i)
    return gid, members


def rd(d, crop, i): return read_rimg(os.path.join(d, crop, 'f%04d.rimg' % i))


def to8(y, ref):
    lo, hi = 0.0, max(float(np.percentile(ref, 99.7)), 1e-3); return np.clip((y - lo) / (hi - lo), 0, 1) ** 0.5 * 255


def align(y_t, y_r, x_r):
    """r -> t 로 정렬한 홀드아웃(RGB)과 정렬 신뢰 마스크."""
    gb = lambda a: cv2.GaussianBlur(a, (0, 0), 2.0)
    a8, b8 = to8(gb(y_t), y_t).astype(np.uint8), to8(gb(y_r), y_t).astype(np.uint8)
    flow = cv2.calcOpticalFlowFarneback(a8, b8, None, 0.5, 4, 25, 4, 7, 1.5, 0)             # t 의 (x,y) 는 r 의 (x+fx, y+fy)
    flowb = cv2.calcOpticalFlowFarneback(b8, a8, None, 0.5, 4, 25, 4, 7, 1.5, 0)
    h, w = y_t.shape; gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + flow[..., 0], gy + flow[..., 1]
    warp = np.stack([cv2.remap(x_r[..., c], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for c in range(3)], axis=2)
    fb = cv2.remap(flowb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) + flow       # 순/역 일관성 (폐색·오정렬 검출)
    d = gb(y_t) - gb(luma(warp)); floor = np.median(np.abs(d)) / 0.6745 + 1e-6
    mask = (np.abs(d) < 3.0 * floor) & (np.hypot(fb[..., 0], fb[..., 1]) < 0.7)
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool); mask[:48] = mask[-48:] = False; mask[:, :48] = mask[:, -48:] = False
    return warp, mask, flow


def run_cli(cli, paths, ci, out, settings, profile, autotune):
    cmd = [cli, '--frames', ','.join(paths), '--center-index', str(ci), '--out', out, '--profile', profile] + (['--auto-tune'] if autotune else []) + (['temporal=%d' % max(1, len(paths) // 2)] if not any(t.startswith('temporal=') for t in settings) else []) + settings   # 센터가 목록 끝이어도 시간 필터가 켜지도록 temporal 을 명시
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(r.stderr[-400:])
    info = {}
    m = re.search(r'sigmaY_bands%=([\d.,]+)', r.stdout)
    if m: info['sig'] = [float(v) / 100 for v in m.group(1).split(',')]
    m = re.search(r'AUTOTUNE (.*)', r.stdout)
    if m: info['auto'] = m.group(1)
    m = re.search(r'avg_ms=([\d.]+)', r.stdout)
    if m: info['ms'] = float(m.group(1))
    return info


def window(gid, members, c_raw, K, timeline):
    """센터(원시 인덱스)의 고유 그룹 g 에서 홀드아웃 g+1 을 빼고 g-K..g-1, g+2..g+K+1 의 프레임 목록을 만든다."""
    g = gid[c_raw]; groups = [x for x in list(range(g - K, g)) + list(range(g + 2, g + K + 2)) if x in members]
    ref = members[g + 1][0]
    if timeline == 'unique': nb = [members[x][0] for x in groups]
    else: nb = [i for x in groups for i in members[x]]
    twins = [i for i in members[g] if i != c_raw] if timeline == 'raw' else []
    return nb + twins, ref


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('settings', nargs='*'); ap.add_argument('--dir', required=True); ap.add_argument('--crop', action='append', required=True)
    ap.add_argument('--centers', default='30,60,90', help='센터 원시 프레임 번호들 (복제 프레임이면 그룹의 첫 프레임으로 맞춘다)')
    ap.add_argument('--cli', default='bind_cli'); ap.add_argument('--timeline', choices=['unique', 'raw'], default='unique'); ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--profile', default='auto-t'); ap.add_argument('--no-auto-tune', action='store_true'); ap.add_argument('--png-dir'); ap.add_argument('--csv')
    ap.add_argument('--time-order', action='store_true', help='프레임을 시간 순서로 넘긴다(센터가 가운데, 플러그인과 같음). 기본은 이전 방식(센터가 마지막) - 이전 기록과 비교할 때')
    ap.add_argument('--light-fix', type=float, default=0.0, help='홀드아웃 프레임과 센터의 완만한 밝기 차이(이 sigma 의 가우시안 저역)를 홀드아웃에서 뺀다. 조명이 변하는 클립(무대 조명)에서는 홀드아웃 자체의 밝기가 센터와 달라, 이웃 쪽으로 밝기가 밀린 결과가 유리하게 나온다')
    a = ap.parse_args()
    gid, members = load_groups(a.dir); rows = []
    hdr = '%-6s %4s %5s | %7s %7s %6s | %5s %5s %5s | %5s | %s' % ('crop', 'ctr', 'nfr', 'mse_in', 'mse_out', 'dB', 'keep1', 'keep2', 'keep3', 'ratio', 'auto')
    print(hdr)
    for crop in a.crop:
        for cs in a.centers.split(','):
            c = members[gid[int(cs)]][0]; nb, r = window(gid, members, c, a.k, a.timeline)
            with tempfile.TemporaryDirectory() as td:
                order = sorted(nb + [c]) if a.time_order else nb + [c]   # time_order: 플러그인처럼 시간 순서로 넘긴다(센터가 가운데). 엔진은 목록 위치 차이를 프레임 간격으로 쓴다
                paths = [os.path.join(a.dir, crop, 'f%04d.rimg' % i) for i in order]; out = os.path.join(td, 'o.rimg')
                info = run_cli(a.cli, paths, order.index(c), out, ['gamma=0'] + a.settings, a.profile, not a.no_auto_tune); o = read_rimg(out)
            xt, xr = rd(a.dir, crop, c), rd(a.dir, crop, r); yt = luma(xt); warp, mask, _ = align(yt, luma(xr), xr); yr = luma(warp); yo = luma(o)
            if a.light_fix > 0:
                mf = mask.astype(np.float32); lp = lambda z: cv2.GaussianBlur((z * mf).astype(np.float32), (0, 0), a.light_fix) / np.maximum(cv2.GaussianBlur(mf, (0, 0), a.light_fix), 1e-3)
                yr = yr + lp(yt - yr)
            e_in = float(np.mean((yt - yr)[mask] ** 2)); e_out = float(np.mean((yo - yr)[mask] ** 2))
            sy = float(np.sqrt(np.sum(np.square(info.get('sig', [0])))))
            bi, bo, br = bands(yt), bands(yo), bands(yr); keep = []
            for j in range(3):
                den = float(np.sum((bi[j] * br[j])[mask])); keep.append(float(np.sum((bo[j] * br[j])[mask]) / den) if den > 1e-9 else float('nan'))
            ratio = float(np.sqrt(np.mean(bo[0][mask] ** 2) / np.mean(bi[0][mask] ** 2)))
            row = dict(crop=crop, center=c, nfr=len(nb), mse_in=e_in * 1e6, mse_out=e_out * 1e6, db=10 * np.log10(e_in / e_out), keep1=keep[0], keep2=keep[1], keep3=keep[2], ratio=ratio, mask=float(mask.mean()), sigY=sy, auto=info.get('auto', ''))
            rows.append(row)
            print('%-6s %4d %5d | %7.1f %7.1f %+6.2f | %5.3f %5.3f %5.3f | %5.3f | %s  (mask %.0f%%, sigY %.2f%%)' % (crop, c, len(nb), row['mse_in'], row['mse_out'], row['db'], keep[0], keep[1], keep[2], ratio, row['auto'], 100 * row['mask'], 100 * sy))
            if a.png_dir:
                os.makedirs(a.png_dir, exist_ok=True); h, w, _ = xt.shape; s = 360; y0, x0 = h // 2 - s // 2, w // 2 - s // 2; sl = (slice(y0, y0 + s), slice(x0, x0 + s))
                g = 1.0 / max(float(np.percentile(xt, 99.5)), 1e-3)
                strip = np.concatenate([np.clip(xt[sl] * g, 0, 1) ** 0.6, np.clip(o[sl] * g, 0, 1) ** 0.6], axis=1)
                save_image(os.path.join(a.png_dir, '%s_%03d_%s.png' % (crop, c, a.timeline)), strip, bits=8)
    if rows:
        m = lambda k: float(np.nanmean([r[k] for r in rows]))
        print('MEAN  mse_out %.1f (in %.1f) dB %+.2f | keep %.3f %.3f %.3f | ratio %.3f' % (m('mse_out'), m('mse_in'), m('db'), m('keep1'), m('keep2'), m('keep3'), m('ratio')))
    if a.csv and rows:
        with open(a.csv, 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return 0


if __name__ == '__main__': sys.exit(main())
