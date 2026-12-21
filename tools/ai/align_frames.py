#!/usr/bin/env python3
"""4K 프레임 56..111 을 공통 기준으로 정렬(-sh_i, Lanczos)해 float16 npy 로 저장하고 전체 합을 만든다 (gen_samples.py 의 정답용)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import static_eval as se
from convert import read_rimg
from concurrent.futures import ThreadPoolExecutor
sh = np.array(json.load(open('/tmp/st/sh.json')))
def one(i):
    x = read_rimg('/tmp/ai/v/full/f%04d.rimg' % i)
    y = se.shift_img(x, -sh[i - 56][0], -sh[i - 56][1])
    np.save('/tmp/ai/al/a%04d.npy' % i, y.astype(np.float16))
    return i
with ThreadPoolExecutor(4) as ex: list(ex.map(one, range(56, 112)))
S = None
for i in range(56, 112):
    a = np.load('/tmp/ai/al/a%04d.npy' % i).astype(np.float32); S = a if S is None else S + a
np.save('/tmp/ai/al/sum.npy', S)
print('done', S.shape, S.mean())
