#!/usr/bin/env python3
"""Bind 화질 평가: 정지 장면을 여러 프레임 촬영한 데이터셋으로 '정답'을 만들고, bind_cli 결과를 비교한다.

데이터셋 구조 (장면 하나 = 폴더 하나, 프레임은 이름순):
  dataset/
    sonyA7S3_ISO12800_slog3/  frame_0000.tif ... frame_0059.tif      <- 삼각대, 정지 장면, 같은 설정으로 연속 촬영
    canonR5_ISO6400_rec709/   ...
정답(reference) = 테스트 프레임(앞 N장)을 제외한 나머지 프레임의 평균 -> 노이즈가 약 1/sqrt(M)로 줄어든 영상.

사용:
  python evaluate.py --dataset dataset --cli bind_cli.exe --backend cuda "quality=1 lumaNR=80 detail=50"
  python evaluate.py --dataset dataset --cli bind_cli.exe --no-reference         # 움직이는/핸드헬드 장면: 정답 없이 대역별 에너지 비율만
옵션: --test-frames 5  --crop x,y,w,h  --gamma 0|1(리니어)  --compare cpu(해당 백엔드와 결과 일치 검사)  --out results  --iters N
"""
import argparse, csv, glob, os, re, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import load_image, write_rimg, read_rimg, save_image, crop_to, parse_crop

K1 = np.array([1, 4, 6, 4, 1], np.float32) / 16


def _conv(img, st, axis):
    out = np.zeros_like(img); n = img.shape[axis]
    for i, w in enumerate(K1):
        out += w * np.take(img, np.clip(np.arange(n) + (i - 2) * st, 0, n - 1), axis=axis)
    return out


def luma(rgb): return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def bands(y, levels=4):
    cur, out = y, []
    for j in range(levels):
        nx = _conv(_conv(cur, 1 << j, 0), 1 << j, 1); out.append(cur - nx); cur = nx
    return out


def psnr(a, b, m=16):
    d = (a - b)[m:-m, m:-m]; return 10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12))


def band_metrics(out, noisy, ref, m=16):
    bo, bn = bands(luma(out)), bands(luma(noisy)); br = bands(luma(ref)) if ref is not None else None; rows = []
    for j in range(len(bo)):
        sl = (slice(m, -m), slice(m, -m)); o, n = bo[j][sl], bn[j][sl]
        if br is None: rows.append((float(np.sqrt(np.mean(o * o)) / max(np.sqrt(np.mean(n * n)), 1e-12)), None)); continue
        r = br[j][sl]; weak = float(np.sqrt(np.mean(r * r))) < 0.25 * float(np.sqrt(np.mean((n - r) ** 2)))   # 정답 신호가 노이즈보다 훨씬 작으면 보존율이 무의미
        keep = None if weak else float(np.sum(o * r) / max(np.sum(r * r), 1e-12)); err = float(np.sqrt(np.mean((o - r) ** 2)) / max(np.sqrt(np.mean((n - r) ** 2)), 1e-12)); rows.append((keep, err))
    return rows


def run_cli(cli, frames, center, out, backend, settings, iters, compare, workdir, profile):
    paths = []
    for i, f in enumerate(frames):
        p = os.path.join(workdir, 'f%d.rimg' % i); write_rimg(p, f); paths.append(p)
    cmd = [cli, '--frames', ','.join(paths), '--center-index', str(center), '--out', out, '--backend', backend, '--iters', str(iters), '--profile', profile] + settings
    if compare: cmd += ['--compare', compare]
    r = subprocess.run(cmd, capture_output=True, text=True)
    info = {'stdout': r.stdout, 'stderr': r.stderr, 'rc': r.returncode}
    m = re.search(r'TIME .*avg_ms=([\d.]+) min_ms=([\d.]+) mpix_per_s=([\d.]+)', r.stdout)
    if m: info['avg_ms'], info['min_ms'], info['mpix'] = float(m.group(1)), float(m.group(2)), float(m.group(3))
    m = re.search(r'COMPARE .* max_abs_diff=([\d.]+) mean_abs_diff=([\d.]+)', r.stdout)
    if m: info['cmp_max'], info['cmp_mean'] = float(m.group(1)), float(m.group(2))
    m = re.search(r'PROFILE blocks=(\d+) sigmaY_bands%=([\d.,]+)', r.stdout)
    if m: info['profile'] = 'blocks=%s sigma%%=%s' % (m.group(1), m.group(2))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('settings', nargs='*', help='key=value 설정 (예: quality=1 lumaNR=80 detail=50 noiseLevel=0)')
    ap.add_argument('--dataset', required=True); ap.add_argument('--cli', default='bind_cli'); ap.add_argument('--backend', default='cpu')
    ap.add_argument('--test-frames', type=int, default=5); ap.add_argument('--crop'); ap.add_argument('--gamma', type=int, default=0)
    ap.add_argument('--no-reference', action='store_true'); ap.add_argument('--compare'); ap.add_argument('--out', default='results'); ap.add_argument('--iters', type=int, default=1)
    ap.add_argument('--profile', default='auto', help='auto | none | 프로파일 파일'); ap.add_argument('--strip-size', type=int, default=400)
    a = ap.parse_args(); crop = parse_crop(a.crop); os.makedirs(a.out, exist_ok=True)
    scenes = sorted(d for d in glob.glob(os.path.join(a.dataset, '*')) if os.path.isdir(d))
    if not scenes: print('데이터셋 폴더에 장면 폴더가 없습니다:', a.dataset); return 2
    settings = ['gamma=%d' % a.gamma] + a.settings; rows = []; header = ['scene', 'noisy_psnr', 'out_psnr', 'delta_psnr'] + sum([['b%d_keep' % (j + 1), 'b%d_err' % (j + 1)] for j in range(4)], []) + ['ms', 'profile', 'compare_max_diff']
    for sc in scenes:
        files = sorted(f for f in glob.glob(os.path.join(sc, '*')) if f.lower().endswith(('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.exr')))
        n = a.test_frames
        if len(files) < n + (1 if a.no_reference else 8): print('건너뜀(프레임 부족): %s (%d장)' % (sc, len(files))); continue
        test = [crop_to(load_image(f), crop) for f in files[:n]]; center = n // 2; ref = None
        if not a.no_reference:
            acc = None
            for f in files[n:]:
                im = crop_to(load_image(f), crop); acc = im.astype(np.float64) if acc is None else acc + im
            ref = (acc / (len(files) - n)).astype(np.float32)
        name = os.path.basename(sc.rstrip('/\\')); outp = os.path.join(a.out, name + '.rimg')
        with tempfile.TemporaryDirectory() as td: info = run_cli(a.cli, test, center, outp, a.backend, settings, a.iters, a.compare, td, a.profile)
        if info['rc'] not in (0,) and 'avg_ms' not in info:
            print('실패:', name, info['stderr'].strip()[:300]); continue
        out = read_rimg(outp); noisy = test[center]; bm = band_metrics(out, noisy, ref)
        row = {'scene': name, 'ms': info.get('avg_ms', ''), 'profile': info.get('profile', ''), 'compare_max_diff': info.get('cmp_max', '')}
        if ref is not None:
            row.update(noisy_psnr=psnr(noisy, ref), out_psnr=psnr(out, ref)); row['delta_psnr'] = row['out_psnr'] - row['noisy_psnr']
        for j, (k, e) in enumerate(bm): row['b%d_keep' % (j + 1)] = k if k is not None else ''; row['b%d_err' % (j + 1)] = e if e is not None else ''
        rows.append(row)
        # 육안 비교 스트립: 노이즈 | 결과 | 정답(또는 제거된 노이즈)
        s = a.strip_size; h, w, _ = noisy.shape; y0, x0 = max(0, h // 2 - s // 2), max(0, w // 2 - s // 2); sl = (slice(y0, y0 + s), slice(x0, x0 + s))
        third = ref[sl] if ref is not None else np.clip(0.5 + 8 * (noisy[sl] - out[sl]), 0, 1)
        save_image(os.path.join(a.out, name + '_strip.png'), np.concatenate([noisy[sl], out[sl], third], axis=1), bits=8)
        print('%-34s ' % name + (('PSNR %.2f -> %.2f dB (%+.2f)  ' % (row['noisy_psnr'], row['out_psnr'], row['delta_psnr'])) if ref is not None else '') +
              ' '.join(('b%d keep %s' % (j + 1, ('%.2f' % k) if k is not None else '--') + (' err %.2f' % e if e is not None else ' ratio')) if e is not None else ('b%d ratio %.2f' % (j + 1, k)) for j, (k, e) in enumerate(bm[:3])) + ('  %.0f ms' % info['avg_ms'] if 'avg_ms' in info else ''))
        if 'cmp_max' in info: print('    CPU/GPU 일치 검사: max diff %.5f %s' % (info['cmp_max'], 'OK' if info['cmp_max'] < 2e-3 else 'MISMATCH'))
    with open(os.path.join(a.out, 'results.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=header, extrasaction='ignore'); wr.writeheader(); wr.writerows(rows)
    if rows and not a.no_reference:
        mean = lambda k: float(np.mean([r[k] for r in rows if r.get(k) not in (None, '')] or [float('nan')]))
        print('\n평균: ΔPSNR %+.2f dB | b1 keep %.2f err %.2f | b2 keep %.2f err %.2f | b3 keep %.2f err %.2f' % (mean('delta_psnr'), mean('b1_keep'), mean('b1_err'), mean('b2_keep'), mean('b2_err'), mean('b3_keep'), mean('b3_err')))
        print('해석: keep = 디테일 보존율(1.0이 손상 없음, 낮을수록 뭉개짐) / err = 노이즈 잔류(정답 대비 오차, 입력 대비 비율, 낮을수록 노이즈가 잘 지워짐)')
    print('결과 저장:', os.path.abspath(a.out)); return 0


if __name__ == '__main__': sys.exit(main())
