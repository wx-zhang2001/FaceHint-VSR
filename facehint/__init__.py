"""FaceHint: reference hints written in FlashVSR+'s own condition language.

The generic one-step VSR model (FlashVSR+ Turbo) stays frozen and still performs
the super-resolution. FaceHint only edits the LQ-condition tokens that cover
faces, using a reference photo encoded by FlashVSR+'s own LQ projection and a
3D canonical face coordinate (FACE_RoPE) for correspondence.
"""

__version__ = "0.1.0"
