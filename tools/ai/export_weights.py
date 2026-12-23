#!/usr/bin/env python3
"""학습된 AI 보정 U-Net(torch state_dict) -> src/nr_ai_weights.h (엔진 k_ai 배치).
  python tools/ai/export_weights.py MODEL.pt[,MODEL2.pt] src/nr_ai_weights.h [--note "학습 메모"] [--scale 0.7]
배치(층마다, 출력 채널 G = 24 개 묶음마다): 가중치 [cin][탭][G] (탭 = ky*폭+kx, 3x3 은 9개, 2x2 는 4개) 다음 bias[G]. 마지막 층은 출력이 3개라 나머지를 0 으로 채운다."""
import argparse, os, sys, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ai_common import Net, NF
G = 24
ap = argparse.ArgumentParser(); ap.add_argument('model', help='MODEL.pt, 또는 평균할 A.pt,B.pt'); ap.add_argument('out'); ap.add_argument('--note', default=''); ap.add_argument('--scale', type=float, default=1.0, help='보정량 배율(마지막 층에 곱한다)')
a = ap.parse_args(); sds = [torch.load(m, map_location='cpu') for m in a.model.split(',')]; sd = {k: sum(d[k] for d in sds) / len(sds) for k in sds[0]}   # 쉼표로 여러 개를 주면 가중치를 평균한다
ch = (sd['e0.0.weight'].shape[0], sd['d1.weight'].shape[0], sd['d2.weight'].shape[0]); cnt = lambda p: sum(k.startswith(p + '.') and k.endswith('.weight') for k in sd)
net = Net(ch, tuple(cnt(p) for p in ('e0', 'e1', 'm', 'x1', 'x0'))); net.load_state_dict(sd); assert all(c % G == 0 for c in ch)
with torch.no_grad(): net.out.weight.mul_(a.scale); net.out.bias.mul_(a.scale)
flat, layers = [], []
for q in net.order():
    up = isinstance(q, torch.nn.ConvTranspose2d); w = q.weight.detach().numpy(); w = w.transpose(1, 0, 2, 3) if up else w; b = q.bias.detach().numpy(); co, ci, kh, kw = w.shape
    layers.append((5 if up else 4 if q.stride[0] == 2 else 2, len(flat), ci, co, int(q is not net.out)))
    for g in range(0, co, G):
        p = np.zeros((ci, kh * kw, G), np.float32); n = min(G, co - g); p[:, :, :n] = w[g:g + n].reshape(n, ci, kh * kw).transpose(1, 2, 0); bp = np.zeros(G, np.float32); bp[:n] = b[g:g + n]
        flat += p.ravel().tolist() + bp.tolist()
with open(a.out, 'w') as f:
    f.write('// nr_ai_weights.h - AI 보정 U-Net 가중치 (tools/ai/export_weights.py 로 생성, 손으로 고치지 말 것)\n')
    if a.note: f.write('// %s\n' % a.note)
    f.write('#pragma once\n#include "nr_kargs.h"\nnamespace nr {\n')
    f.write('static_assert(NR_AI_G == %d && NR_AI_NF == %d, "nr_ai_weights.h does not match nr_kargs.h");\n' % (G, NF))
    f.write('static const int kAiCh[3] = { %d, %d, %d };   // 해상도 단계(전체, 1/2, 1/4)마다 채널 수\n' % ch)
    f.write('struct AiLayer { int mode, off, cin, cout, relu; };   // mode 는 k_ai 의 I_FIRST: 2 = 3x3 합성곱, 4 = 절반 크기로, 5 = 두 배 크기로 + 같은 단계 특징 더하기\n')
    f.write('static const int kAiLayers = %d;\nstatic const AiLayer kAiLayer[%d] = { %s };\n' % (len(layers), len(layers), ', '.join('{ %d, %d, %d, %d, %d }' % l for l in layers)))
    f.write('static const int kAiWeightCount = %d;\nstatic const float kAiWeights[%d] = {\n' % (len(flat), len(flat)))
    lit = lambda v: (lambda t: t + ('' if ('.' in t or 'e' in t) else '.0') + 'f')('%.9g' % v) if np.isfinite(v) else '0.0f'
    for i in range(0, len(flat), 8): f.write('  ' + ', '.join(lit(v) for v in flat[i:i + 8]) + ',\n')
    f.write('};\n}  // namespace nr\n')
print('layers', len(layers), 'channels', ch, 'floats', len(flat))
