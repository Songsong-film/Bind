#!/usr/bin/env python3
"""학습된 AI 보정 CNN(torch state_dict) -> src/nr_ai_weights.h (엔진 k_ai 배치).
  python tools/ai/export_weights.py MODEL.pt[,MODEL2.pt] src/nr_ai_weights.h [--note "학습 메모"] [--scale 0.7]
배치(층마다): 가중치 [cin][9][C] (3x3 위치 k = ky*3+kx) 다음 bias[C]. 마지막 층의 출력은 C 개로 0 을 채운다(k_ai 가 항상 C 개를 계산)."""
import argparse, torch, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('model', help='MODEL.pt, 또는 평균할 A.pt,B.pt'); ap.add_argument('out'); ap.add_argument('--note', default=''); ap.add_argument('--scale', type=float, default=1.0, help='보정량 배율(마지막 층에 곱한다)')
a = ap.parse_args(); sds = [torch.load(m, map_location='cpu') for m in a.model.split(',')]; sd = {k: sum(d[k] for d in sds) / len(sds) for k in sds[0]}   # 쉼표로 여러 개를 주면 가중치를 평균한다
ws = [k for k in sd if k.endswith('.weight')]; C = sd[ws[0]].shape[0]; NF = sd[ws[0]].shape[1]
sd[ws[-1]] = sd[ws[-1]] * a.scale; sd[ws[-1][:-6] + 'bias'] = sd[ws[-1][:-6] + 'bias'] * a.scale
flat, offs = [], []
for wk in ws:
    w = sd[wk].numpy(); b = sd[wk[:-6] + 'bias'].numpy(); co, ci = w.shape[:2]
    wp = np.zeros((ci, 9, C), np.float32); wp[:, :, :co] = w.reshape(co, ci, 9).transpose(1, 2, 0)
    bp = np.zeros(C, np.float32); bp[:co] = b
    offs.append(len(flat)); flat += wp.ravel().tolist() + bp.tolist()
with open(a.out, 'w') as f:
    f.write('// nr_ai_weights.h - AI 보정 CNN 가중치 (tools/ai/export_weights.py 로 생성, 손으로 고치지 말 것)\n')
    if a.note: f.write('// %s\n' % a.note)
    f.write('#pragma once\n#include "nr_kargs.h"\nnamespace nr {\n')
    f.write('static_assert(NR_AI_C == %d && NR_AI_NF == %d, "nr_ai_weights.h does not match nr_kargs.h");\n' % (C, NF))
    f.write('static const int kAiLayers = %d;\nstatic const int kAiLayerOff[%d] = { %s };\n' % (len(ws), len(ws), ', '.join(str(o) for o in offs)))
    f.write('static const int kAiWeightCount = %d;\nstatic const float kAiWeights[%d] = {\n' % (len(flat), len(flat)))
    lit = lambda v: (lambda t: t + ('' if ('.' in t or 'e' in t) else '.0') + 'f')('%.9g' % v) if np.isfinite(v) else '0.0f'
    for i in range(0, len(flat), 8): f.write('  ' + ', '.join(lit(v) for v in flat[i:i + 8]) + ',\n')
    f.write('};\n}  // namespace nr\n')
print('layers', len(ws), 'C', C, 'NF', NF, 'floats', len(flat))
