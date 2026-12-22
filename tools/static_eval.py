#!/usr/bin/env python3
"""삼각대 고정 촬영본 평가: 같은 장면의 여러 프레임 평균(정답)과 비교한다.
tools/extract_video_crops.py 로 만든 크롭 폴더를 쓴다 (정지 구간 [--s0, --s1] 의 프레임이 필요).

원리: 센터 c 의 창(c-K..c+K, 시간 필터 입력)과 앞뒤 여유 프레임을 뺀 나머지 프레임을 평균해 정답으로 쓴다.
 - 삼각대가 미세하게 흔들리므로 프레임마다 전역 이동(서브픽셀)을 위상상관으로 구해 Lanczos 로 센터 좌표에 맞춘다
   (이동 추정은 질감이 있는 --shift-crop 들의 중앙값; 평탄한 크롭은 이동을 못 구한다).
 - 정답의 남은 노이즈(σ²/N)는 mse 에서 빼서 보정한다 (mse_in*(1/N)을 out 에서도 뺀다).
 지표 (Y 휘도): mse_in/mse_out (x1e-6), dB = 10log10(mse_in/mse_out), 대역별 오차 이득 b1..b3 (1 = 가는 디테일), lowdB = 3단계 아래 저주파(얼룩) 오차 이득,
 keepN = <out_N, gt_N>/<in_N, gt_N> (1.0 = 디테일 손상 없음), ratio = 잔류 노이즈 고주파 비, cdB = 색차(직교 반대색 C1+C2) 오차 이득.
사용: python static_eval.py --dir /tmp/st --crop wall --crop glass --centers 70,84 --k 4 --cli ./bind_cli [key=value ...]
필요: numpy, opencv-python(headless), bind_cli."""
import argparse, os, sys, tempfile, json
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import read_rimg, save_image, write_rimg
from video_eval import bands, luma, run_cli


def rd(d, crop, i): return read_rimg(os.path.join(d, crop, 'f%04d.rimg' % i))


def shift_img(x, dx, dy):
    """x 를 (dx,dy) 만큼 옮긴 영상 (Lanczos)."""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return np.stack([cv2.warpAffine(x[..., c], m, (x.shape[1], x.shape[0]), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT) for c in range(x.shape[2])], axis=2) if x.ndim == 3 else cv2.warpAffine(x, m, (x.shape[1], x.shape[0]), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)


def chroma(x):
    """직교 반대색 변환의 색차 2채널 (엔진의 nr_rgb2ycc 와 같은 식)."""
    return np.stack([(x[..., 0] - x[..., 2]) * 0.70710678, (x[..., 0] - 2 * x[..., 1] + x[..., 2]) * 0.40824829], axis=-1)


def gain_e(xt, o, gt, m, n, k):
    """색차 채널 k 의 (입력 오차, 출력 오차) — 정답 잔여 노이즈 보정 포함."""
    ci, co, cg = chroma(xt)[..., k], chroma(o)[..., k], chroma(gt)[..., k]
    ei = float(np.mean((ci - cg)[m] ** 2)); eo = float(np.mean((co - cg)[m] ** 2))
    return np.array([ei * (1 - 1 / n), eo - ei / n])


def estimate_shifts(d, crops, idx):
    """각 프레임이 구간 평균에 대해 얼마나 이동했는지 (x, y) 를 구한다. 질감 있는 크롭들의 중앙값, 2회 반복."""
    out = []
    for crop in crops:
        y = np.stack([luma(rd(d, crop, i)) for i in idx]).astype(np.float32); win = cv2.createHanningWindow((y.shape[2], y.shape[1]), cv2.CV_32F)
        sh = np.zeros((len(idx), 2))
        for _ in range(2):
            ref = np.mean([shift_img(y[k], -sh[k, 0], -sh[k, 1]) for k in range(len(idx))], axis=0).astype(np.float32)
            for k in range(len(idx)):
                sh[k] = cv2.phaseCorrelate(ref, y[k], win)[0]
        out.append(sh - sh.mean(0))
    return np.median(np.stack(out), axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('settings', nargs='*'); ap.add_argument('--dir', required=True); ap.add_argument('--crop', action='append', required=True)
    ap.add_argument('--shift-crop', action='append', help='이동 추정에 쓸 크롭(기본: glass,cable,text 중 있는 것)')
    ap.add_argument('--s0', type=int, default=56); ap.add_argument('--s1', type=int, default=111); ap.add_argument('--centers', default='70,84')
    ap.add_argument('--k', type=int, default=4, help='센터 양쪽 이웃 수(temporal)'); ap.add_argument('--margin', type=int, default=2, help='정답에서 창 바깥으로 더 빼는 프레임 수')
    ap.add_argument('--cli', default='bind_cli'); ap.add_argument('--profile', default='auto-t'); ap.add_argument('--no-auto-tune', action='store_true')
    ap.add_argument('--no-align', action='store_true', help='정답 만들 때 이동 보정 안 함')
    ap.add_argument('--ideal', action='store_true', help='bind_cli 대신 창(센터±K)의 이동 보정 평균을 출력으로 쓴다: 정지 장면에서 시간 필터가 낼 수 있는 이론상 한계(참고값)')
    ap.add_argument('--pan', help='vx,vy: 장면을 프레임마다 (vx,vy) 화소씩 움직인 것으로 바꾼다. 정답(GT)을 옮긴 장면 + 원본 프레임의 실제 노이즈(센서 고정)를 합성해, 실제 노이즈로 움직임 처리를 평가한다'); ap.add_argument('--png-dir'); ap.add_argument('--shifts-json')
    ap.add_argument('--obj', help='vx,vy[,gain[,size]]: 크롭 가운데의 정사각형 물체(정답을 180도 돌려 gain 배 밝기, 기본 0.8, 한 변 128)가 프레임마다 (vx,vy) 움직인다. 배경은 정지(또는 --pan). 가림/드러남 처리(고스팅)를 실제 노이즈로 평가하고, 가려지거나 드러나는 화소만의 오차 이득(occ dB)을 따로 낸다')
    ap.add_argument('--light', type=float, default=0.0, help='조명 변화 합성: 센터에서 멀어질수록 프레임마다 밝기가 (이 값) x 완만한 무늬(크롭 안에서 0.3~1)만큼 달라진다(정답은 센터 밝기). 예 0.004 = 프레임당 코드값 0.4%%')
    a = ap.parse_args()
    idx = list(range(a.s0, a.s1 + 1)); sc = a.shift_crop or [c for c in ('glass', 'cable', 'text') if os.path.isdir(os.path.join(a.dir, c))]
    if a.shifts_json and os.path.exists(a.shifts_json): sh = np.array(json.load(open(a.shifts_json)))
    else:
        sh = estimate_shifts(a.dir, sc, idx)
        if a.shifts_json: json.dump(sh.tolist(), open(a.shifts_json, 'w'))
    if a.no_align: sh[:] = 0
    print('shifts px: x %.2f..%.2f  y %.2f..%.2f (frames %d..%d)' % (sh[:, 0].min(), sh[:, 0].max(), sh[:, 1].min(), sh[:, 1].max(), a.s0, a.s1))
    rows = []; pool = [[0.0, 0.0] for _ in range(3)]
    print('%-6s %4s %4s | %7s %7s %6s | %6s %6s %6s %6s | %5s %5s %5s | %5s | %6s | %s' % ('crop', 'ctr', 'Ngt', 'mse_in', 'mse_out', 'dB', 'b1dB', 'b2dB', 'b3dB', 'lowdB', 'keep1', 'keep2', 'keep3', 'ratio', 'cdB', 'auto'))
    for crop in a.crop:
        for cs in a.centers.split(','):
            c = int(cs); K = a.k; win = list(range(c - K, c + K + 1)); excl = set(range(c - K - a.margin, c + K + a.margin + 1))
            if win[0] < a.s0 or win[-1] > a.s1: print('센터 %d: 창이 구간 밖' % c); continue
            gtf = [i for i in idx if i not in excl]; dc = sh[c - a.s0]; acc = 0
            for i in gtf: acc = acc + shift_img(rd(a.dir, crop, i), dc[0] - sh[i - a.s0][0], dc[1] - sh[i - a.s0][1])
            gt = acc / len(gtf); xt = rd(a.dir, crop, c)
            with tempfile.TemporaryDirectory() as td:
                paths = [os.path.join(a.dir, crop, 'f%04d.rimg' % i) for i in win]; out = os.path.join(td, 'o.rimg')
                if a.pan or a.obj or a.light:
                    vx, vy = [float(t) for t in a.pan.split(',')] if a.pan else (0.0, 0.0); paths = []; gt0 = gt
                    if a.obj:
                        ov = [float(t) for t in a.obj.split(',')]; ox, oy = ov[0], ov[1]; og = ov[2] if len(ov) > 2 else 0.8; osz = int(ov[3]) if len(ov) > 3 else 128
                        h_, w_ = gt.shape[:2]; tex = gt[::-1, ::-1] * og; base_m = np.zeros((h_, w_), np.float32); base_m[(h_ - osz) // 2:(h_ + osz) // 2, (w_ - osz) // 2:(w_ + osz) // 2] = 1
                        def comp(dt):   # 배경(정지 또는 pan) 위에 dt 만큼 움직인 물체를 얹는다
                            bg = shift_img(gt0, dt * vx, dt * vy); mk = shift_img(base_m, dt * ox, dt * oy)[..., None]
                            return bg * (1 - mk) + shift_img(tex, dt * ox, dt * oy) * mk, mk[..., 0] > 0.5
                        gt, m0 = comp(0); occ = np.zeros(m0.shape, bool)
                        for i in win: occ |= comp(i - c)[1] != m0
                    for i in win:
                        nz = shift_img(rd(a.dir, crop, i), dc[0] - sh[i - a.s0][0], dc[1] - sh[i - a.s0][1]) - gt0                      # 이 프레임의 실제 노이즈(센터 좌표계)
                        fr = (comp(i - c)[0] if a.obj else shift_img(gt0, (i - c) * vx, (i - c) * vy)) + nz
                        if a.light:
                            hh, ww = fr.shape[:2]; yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32); fr = fr + ((i - c) * a.light * (0.65 + 0.35 * np.sin(xx / 60.0 + 0.7) * np.cos(yy / 80.0)))[..., None] * np.float32([1.0, 0.9, 0.75])
                        p = os.path.join(td, 'p%d.rimg' % i); write_rimg(p, np.clip(fr, 0, 1).astype(np.float32)); paths.append(p)
                    xt = read_rimg(paths[K])
                if a.ideal: info = {'auto': 'ideal'}; o = sum(shift_img(rd(a.dir, crop, i), dc[0] - sh[i - a.s0][0], dc[1] - sh[i - a.s0][1]) for i in win) / len(win)
                else: info = run_cli(a.cli, paths, K, out, ['gamma=0', 'temporal=%d' % K] + a.settings if not any(t.startswith('temporal=') for t in a.settings) else ['gamma=0'] + a.settings, a.profile, not a.no_auto_tune); o = read_rimg(out)
            yt, yg, yo = luma(xt), luma(gt), luma(o); m = np.zeros(yt.shape, bool); m[24:-24, 24:-24] = True; n = len(gtf)
            e_in = float(np.mean((yt - yg)[m] ** 2)) * (1 - 1 / n); e_out = float(np.mean((yo - yg)[m] ** 2)) - float(np.mean((yt - yg)[m] ** 2)) / n   # 정답 잔여 노이즈 보정
            e_out = max(e_out, 1e-12)
            bi, bo, bg = bands(yt), bands(yo), bands(yg); keep = []; bdb = []
            for j in range(3):
                ei = float(np.mean(((bi[j] - bg[j])[m]) ** 2)) * (1 - 1 / n); eo = max(float(np.mean(((bo[j] - bg[j])[m]) ** 2)) - float(np.mean(((bi[j] - bg[j])[m]) ** 2)) / n, 1e-14)
                bdb.append(10 * np.log10(ei / eo)); den = float(np.sum((bi[j] * bg[j])[m])); num = float(np.sum((bo[j] * bg[j])[m])); keep.append(num / den if den > 1e-9 else float('nan')); pool[j][0] += num; pool[j][1] += den
            ratio = float(np.sqrt(np.mean(bo[0][m] ** 2) / np.mean(bi[0][m] ** 2)))
            lo = lambda z: z - sum(bands(z))                                                              # 3단계 아래 저주파
            gain = lambda a_, b_, g_: 10 * np.log10(float(np.mean((a_ - g_)[m] ** 2)) * (1 - 1 / n) / max(float(np.mean((b_ - g_)[m] ** 2)) - float(np.mean((a_ - g_)[m] ** 2)) / n, 1e-14))
            ldb = gain(lo(yt), lo(yo), lo(yg)); cdb = 10 * np.log10(sum(gain_e(xt, o, gt, m, n, k) for k in (0, 1))[0] / max(sum(gain_e(xt, o, gt, m, n, k) for k in (0, 1))[1], 1e-14))
            row = dict(crop=crop, c=c, n=n, e_in=e_in * 1e6, e_out=e_out * 1e6, db=10 * np.log10(e_in / e_out), b=bdb, keep=keep, ratio=ratio, ldb=ldb, cdb=cdb); rows.append(row)
            if a.obj:   # 가려지거나 드러나는 화소만: 고스팅이 생기는 곳
                mo = m & occ; row['odb'] = 10 * np.log10(float(np.mean((yt - yg)[mo] ** 2)) * (1 - 1 / n) / max(float(np.mean((yo - yg)[mo] ** 2)) - float(np.mean((yt - yg)[mo] ** 2)) / n, 1e-14))
            print('%-6s %4d %4d | %7.1f %7.1f %+6.2f | %+6.2f %+6.2f %+6.2f %+6.2f | %5.3f %5.3f %5.3f | %5.3f | %+6.2f | %s%s' % (crop, c, n, row['e_in'], row['e_out'], row['db'], *bdb, ldb, *keep, ratio, cdb, info.get('auto', ''), ' occ %+6.2f' % row['odb'] if a.obj else ''))
            if a.png_dir:
                os.makedirs(a.png_dir, exist_ok=True); h, w, _ = xt.shape; s = 300; y0, x0 = h // 2 - s // 2, w // 2 - s // 2; sl = (slice(y0, y0 + s), slice(x0, x0 + s))
                g = 1.0 / max(float(np.percentile(gt, 99.5)), 1e-3)
                strip = np.concatenate([np.clip(z[sl] * g, 0, 1) ** 0.6 for z in (xt, o, gt)], axis=1)
                save_image(os.path.join(a.png_dir, '%s_%03d.png' % (crop, c)), strip, bits=8)
    if rows:
        mm = lambda f: float(np.nanmean([f(r) for r in rows]))
        print('MEAN  mse_in %.1f mse_out %.1f dB %+.2f | band dB %+.2f %+.2f %+.2f low %+.2f | pooled keep %.3f %.3f %.3f | ratio %.3f | chroma dB %+.2f' % (mm(lambda r: r['e_in']), mm(lambda r: r['e_out']), mm(lambda r: r['db']), *[mm(lambda r, j=j: r['b'][j]) for j in range(3)], mm(lambda r: r['ldb']), *[pool[j][0] / pool[j][1] for j in range(3)], mm(lambda r: r['ratio']), mm(lambda r: r['cdb'])) + (' | occ dB %+.2f' % mm(lambda r: r['odb']) if a.obj else ''))
    return 0


if __name__ == '__main__': sys.exit(main())
