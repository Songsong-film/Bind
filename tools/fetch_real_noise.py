#!/usr/bin/env python3
"""실촬영 노이즈 평가 세트 만들기: NIND(Natural Image Noise Dataset)의 공개 미러에서 (고ISO 노이즈, 저ISO 기준) 쌍을 받아
nr_real_eval 이 읽는 파일(.nrpf)로 변환한다. 대용량 데이터는 저장소에 넣지 않는다 - 이 스크립트가 받아서 --out 폴더에만 쓴다.

  python tools/fetch_real_noise.py --out realset
  nr_real_eval realset            (tests/nr_real_eval.cpp)

데이터: https://huggingface.co/datasets/dronefreak/NIND (비공식 미러, 원본은 Wikimedia Commons 'Natural Image Noise Dataset',
        Brummer & De Vleeschouwer, CVPRW 2019). 파일별 CC0 / CC BY 4.0 / 공개 도메인. 저작자 표시는 --out/ATTRIBUTION.csv 에 같이 저장한다.
        'data' 설정 = 이미지마다 가운데 384x384 영역을 원본 화소 그대로(16비트 포함) 잘라 둔 것(약 470 MB).
        카메라: Fujifilm X-T1, Canon 500D/6D/7D/D60, Nikon Z6/D40, Panasonic GH1.
필요 패키지: numpy, pyarrow, opencv-python(-headless)  (16비트 PNG 는 OpenCV 로만 정확히 읽힌다)

출력 형식 .nrpf: 'NRPF' + int32 w,h + float32 RGB(위->아래, 0..1) w*h*3.   manifest.csv: id,scene,camera,iso,iso_value,noisy,ref,bits,license
"""
import argparse, csv, io, os, struct, sys, urllib.request
import numpy as np

REPO = 'https://huggingface.co/datasets/dronefreak/NIND/resolve/main'
SHARDS = 9


def fetch(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0: return
    tmp = dst + '.part'
    print('download', url, flush=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, 'wb') as f:
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b)
    os.replace(tmp, dst)


def decode(png_bytes):
    import cv2
    a = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None: return None, 0
    bits = 16 if a.dtype == np.uint16 else 8
    if a.ndim == 2: a = np.stack([a] * 3, axis=2)
    a = a[:, :, :3][:, :, ::-1]                       # BGR -> RGB (알파 제거)
    return (a.astype(np.float32) / (65535.0 if bits == 16 else 255.0)), bits


def write_nrpf(path, rgb):
    h, w, _ = rgb.shape
    with open(path, 'wb') as f:
        f.write(b'NRPF' + struct.pack('<ii', w, h)); f.write(np.ascontiguousarray(rgb, np.float32).tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='출력 폴더 (저장소 밖 권장)')
    ap.add_argument('--cache', help='parquet 내려받기 폴더 (기본: <out>/_cache)')
    ap.add_argument('--max-per-camera-scene', type=int, default=0, help='카메라 당 장면 수 상한(0 = 전부). X-T1 이 압도적으로 많아 균형을 맞출 때 사용')
    args = ap.parse_args()
    import pyarrow.parquet as pq
    os.makedirs(args.out, exist_ok=True)
    cache = args.cache or os.path.join(args.out, '_cache'); os.makedirs(cache, exist_ok=True)
    fetch(REPO + '/metadata/attribution.csv', os.path.join(args.out, 'ATTRIBUTION.csv'))
    rows, refs, seen_scene = [], {}, {}
    cols = ['image', 'reference', 'scene', 'iso', 'iso_value', 'is_reference', 'base_iso', 'file', 'camera_model', 'license']
    for i in range(SHARDS):
        p = os.path.join(cache, 'train-%04d.parquet' % i)
        fetch('%s/data/train-%04d.parquet' % (REPO, i), p)
        tbl = pq.read_table(p, columns=cols).to_pylist()
        for r in tbl:
            if r['is_reference'] or r['base_iso'] or r['reference'] is None: continue      # 노이즈 이미지(고ISO)만
            cam = r['camera_model'] or 'unknown'
            if args.max_per_camera_scene:
                seen = seen_scene.setdefault(cam, [])
                if r['scene'] not in seen:
                    if len(seen) >= args.max_per_camera_scene: continue
                    seen.append(r['scene'])
            nz, bn = decode(r['image']['bytes']); rf, br = decode(r['reference']['bytes'])
            if nz is None or rf is None or nz.shape != rf.shape: continue
            fid = os.path.splitext(r['file'])[0].replace(' ', '_')
            nzp = fid + '.nrpf'; write_nrpf(os.path.join(args.out, nzp), nz)
            rfp = 'ref_' + r['scene'].replace(' ', '_') + '.nrpf'
            if rfp not in refs: write_nrpf(os.path.join(args.out, rfp), rf); refs[rfp] = 1
            rows.append({'id': fid, 'scene': r['scene'], 'camera': cam.replace(' ', '_'), 'iso': r['iso'], 'iso_value': r['iso_value'] or 0,
                         'noisy': nzp, 'ref': rfp, 'bits': bn, 'license': r['license']})
        print('shard %d done: %d pairs so far' % (i, len(rows)), flush=True)
    rows.sort(key=lambda r: (r['camera'], r['scene'], r['iso_value'], r['id']))
    with open(os.path.join(args.out, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('wrote %d pairs, %d references to %s' % (len(rows), len(refs), args.out))


if __name__ == '__main__':
    sys.exit(main())
