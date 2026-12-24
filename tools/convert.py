#!/usr/bin/env python3
"""이미지 <-> rimg(half RGBA, 위->아래) 변환. bind_cli 의 입출력 형식.
  python convert.py to-rimg  IN.(png|jpg|tif|exr)  OUT.rimg [--crop x,y,w,h]
  python convert.py from-rimg IN.rimg OUT.png [--bits 8|16] [--gain 1.0]
지원: PNG/TIFF 8/16bit, JPG, EXR(opencv 필요). 정수 포맷은 0..1 로 정규화되고 EXR/float 는 값 그대로 유지된다.
필요 패키지: numpy + (opencv-python 권장 | imageio | pillow 중 하나)."""
import os, struct, sys
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')   # cv2 import 이전에 설정해야 EXR 사용 가능
import numpy as np


def _norm(a):
    if a.dtype == np.uint8: return a.astype(np.float32) / 255.0
    if a.dtype == np.uint16: return a.astype(np.float32) / 65535.0
    return a.astype(np.float32)


def load_image(path):
    """-> float32 HxWx3 RGB"""
    a = None
    try:
        import cv2
        a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if a is not None and a.ndim == 3 and a.shape[2] >= 3:
            a = a[:, :, :3][:, :, ::-1]                      # BGR -> RGB (알파 제거)
    except ImportError:
        pass
    if a is None:
        try:
            import imageio.v3 as iio
            a = iio.imread(path)
        except Exception:
            from PIL import Image
            a = np.asarray(Image.open(path).convert('RGB'))
    if a.ndim == 2: a = np.stack([a] * 3, axis=2)
    if a.shape[2] == 4: a = a[:, :, :3]
    return np.ascontiguousarray(_norm(a))


def write_rimg(path, rgb):
    h, w, _ = rgb.shape
    rgba = np.concatenate([rgb.astype(np.float32), np.ones((h, w, 1), np.float32)], axis=2).astype(np.float16)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sIIIII', b'RIMG', 1, w, h, 1, 1)); f.write(rgba.tobytes())


def read_rimg(path, alpha=False):
    d = open(path, 'rb').read(); magic, ver, w, h, fmt, flags = struct.unpack('<4sIIIII', d[:24])
    if magic != b'RIMG' or fmt != 1: raise ValueError('not a rimg file: ' + path)
    return np.frombuffer(d[24:], np.float16).reshape(h, w, 4).astype(np.float32)[:, :, :4 if alpha else 3]


def save_image(path, rgb, bits=8, gain=1.0):
    a = np.clip(rgb * gain, 0, 1)
    a = (a * (65535 if bits == 16 else 255) + 0.5).astype(np.uint16 if bits == 16 else np.uint8)
    try:
        import cv2
        cv2.imwrite(path, a[:, :, ::-1])
    except ImportError:
        from PIL import Image
        Image.fromarray(a).save(path)


def crop_to(a, crop):
    if not crop: return a
    x, y, w, h = crop; return a[y:y + h, x:x + w]


def parse_crop(s):
    if not s: return None
    p = [int(v) for v in s.split(',')]
    if len(p) != 4: raise ValueError('--crop x,y,w,h')
    return p


if __name__ == '__main__':
    args = sys.argv[1:]
    if len(args) < 3 or args[0] not in ('to-rimg', 'from-rimg'): print(__doc__); sys.exit(2)
    opt = {k: v for k, v in zip(args[3::2], args[4::2])}
    if args[0] == 'to-rimg': write_rimg(args[2], crop_to(load_image(args[1]), parse_crop(opt.get('--crop'))))
    else: save_image(args[2], read_rimg(args[1]), int(opt.get('--bits', 8)), float(opt.get('--gain', 1.0)))
