#!/usr/bin/env python3
"""연속 프레임 크롭(extract_video_crops.py 결과)의 가운데 프레임을 광류로 정렬한 이웃 프레임들과 평균해 '준-정답' 장면 이미지(rimg)를 만든다.
nr_bench 의 NR_BENCH_IMAGE 로 쓰는 용도(실제 질감 + 실제 모션 상황에서 정답이 있는 합성 노이즈 벤치). 진짜 정답이 아니라 노이즈가 1/3 정도로 줄어든 영상이다.
  python make_clip_scene.py DIR CROP CENTER OUT.rimg [--radius 4]"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import read_rimg, write_rimg
from video_eval import align, luma

ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('crop'); ap.add_argument('center', type=int); ap.add_argument('out'); ap.add_argument('--radius', type=int, default=4); a = ap.parse_args()
rd = lambda i: read_rimg(os.path.join(a.dir, a.crop, 'f%04d.rimg' % i))
c = rd(a.center); acc = c.astype(np.float64); wsum = np.ones(c.shape[:2] + (1,))
for k in range(-a.radius, a.radius + 1):
    if k == 0: continue
    x = rd(a.center + k); warp, mask, _ = align(luma(c), luma(x), x); m = mask[..., None].astype(np.float64); acc += warp * m; wsum += m
write_rimg(a.out, (acc / wsum).astype(np.float32)); print('wrote', a.out, c.shape, 'mean weight %.2f' % wsum.mean())
