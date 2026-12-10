"""The two native simulators. Their window (render.h) reads the path of its font from VISTA_FONT."""
import os
from pathlib import Path

os.environ.setdefault('VISTA_FONT', str(Path(__file__).with_name('DejaVuSans.ttf')))
