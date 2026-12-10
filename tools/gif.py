"""Makes a GIF from the frames of `vista eval --frames DIR`:

    python tools/gif.py DIR OUT.gif [--width 960] [--fps 20] [--colors 128] [--hold 2.0]

All frames share one palette, taken from a sample of them, so the colours do not flicker (an octree palette, which
keeps the few bright colours of the scene). --hold keeps the last frame for that many seconds before the loop
restarts.
"""
import argparse
from pathlib import Path

from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('frames')
parser.add_argument('out')
parser.add_argument('--width', type=int, default=960)
parser.add_argument('--fps', type=float, default=20)
parser.add_argument('--colors', type=int, default=128)
parser.add_argument('--hold', type=float, default=2.0)
args = parser.parse_args()

paths = sorted(Path(args.frames).glob('*.png'))
if not paths:
    raise SystemExit(f'no PNG frames in {args.frames}')


def load(path):
    img = Image.open(path).convert('RGB')
    return img.resize((args.width, round(img.height * args.width / img.width)), Image.LANCZOS)


sample = [load(p) for p in paths[::max(1, len(paths) // 8)]]
sheet = Image.new('RGB', (sample[0].width, sample[0].height * len(sample)))
for k, img in enumerate(sample):
    sheet.paste(img, (0, k * img.height))
palette = sheet.quantize(args.colors, method=Image.Quantize.FASTOCTREE)

frames = [load(p).quantize(palette=palette, dither=Image.Dither.NONE) for p in paths]
durations = [round(1000 / args.fps)] * len(frames)
durations[-1] += round(1000 * args.hold)
frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)
print(f'wrote {args.out}: {len(frames)} frames, {Path(args.out).stat().st_size / 1e6:.1f} MB')
