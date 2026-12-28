"""HamAva: a small Persian/English studio for ZONOS3-Small."""

import os

# The models that read Persian multiply small matrices: threads only wait for each other, on a busy computer 20 times longer.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "0.1.0"
