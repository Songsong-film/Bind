#!/usr/bin/env python3
"""영상 파일 -> 연속 프레임의 크롭들을 rimg(half RGBA) 로 저장한다. 실촬영 영상 평가용 (tools/video_eval.py, bind_cli 입력 형식).
  python extract_video_crops.py VIDEO OUTDIR --crop 이름=x,y,w,h [--crop ...] [--start N] [--count N]
저장: OUTDIR/<이름>/f0000.rimg ...  와  OUTDIR/frames.csv (index,dup_of_prev: 직전 프레임과 화소가 완전히 같으면 1)
- 영상은 ffmpeg 로 16bit RGB 로 푼다(감마 인코딩 값 그대로, 0..1). 노이즈 제거/색 변환 없음.
- dup_of_prev: 24p -> 29.97 변환 소스처럼 프레임이 복제된 영상을 찾기 위한 표시. 복제 프레임은 노이즈까지 같아서 시간 필터가 이웃 평균 효과를 못 낸다.
  전체 프레임 기준으로 판정한다(크롭만 보지 않음).
필요: ffmpeg/ffprobe, numpy."""
import argparse, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import write_rimg


def probe(video):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', video], capture_output=True, text=True, check=True)
    w, h = [int(v) for v in r.stdout.strip().split(',')[:2]]
    return w, h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('outdir'); ap.add_argument('--crop', action='append', required=True, help='이름=x,y,w,h')
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--count', type=int, default=0, help='0 = 끝까지')
    a = ap.parse_args()
    crops = {}
    for c in a.crop:
        name, v = c.split('='); x, y, w, h = [int(t) for t in v.split(',')]; crops[name] = (x, y, w, h); os.makedirs(os.path.join(a.outdir, name), exist_ok=True)
    W, H = probe(a.video)
    cmd = ['ffmpeg', '-v', 'error', '-i', a.video, '-an', '-vf', 'select=gte(n\\,%d)' % a.start, '-vsync', '0']
    if a.count: cmd += ['-frames:v', str(a.count)]
    cmd += ['-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE); fsz = W * H * 6; prev = None; rows = []; i = 0
    while True:
        buf = p.stdout.read(fsz)
        if len(buf) < fsz: break
        fr = np.frombuffer(buf, np.uint16).reshape(H, W, 3)
        dup = int(prev is not None and np.array_equal(prev, fr)); rows.append((a.start + i, dup))
        for name, (x, y, w, h) in crops.items():
            write_rimg(os.path.join(a.outdir, name, 'f%04d.rimg' % (a.start + i)), fr[y:y + h, x:x + w].astype(np.float32) / 65535.0)
        prev = fr.copy(); i += 1
    p.wait()
    with open(os.path.join(a.outdir, 'frames.csv'), 'w') as f:
        f.write('index,dup_of_prev\n'); [f.write('%d,%d\n' % r) for r in rows]
    print('frames %d (dup %d) -> %s' % (len(rows), sum(r[1] for r in rows), a.outdir)); return 0


if __name__ == '__main__': sys.exit(main())
