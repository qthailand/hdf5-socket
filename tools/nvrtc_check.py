# -*- coding: utf-8 -*-
"""Compile the fused CUDA kernels with NVRTC (what CuPy's RawKernel uses), without a GPU.

A kernel that does not compile here would not compile on the Jetson either (CuPy then keeps
the CuPy calls). Needs the CUDA toolkit's ``nvrtc64_*.dll`` / ``libnvrtc.so``; the target is the
Orin's ``sm_87`` unless ``--arch`` says otherwise.

    python tools/nvrtc_check.py [--arch compute_87]
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _library():
    names = []
    for base in filter(None, [os.environ.get('CUDA_PATH'), r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA',
                              '/usr/local/cuda']):
        names += sorted(glob.glob(os.path.join(base, '**', 'nvrtc64_*_0.dll'), recursive=True))
        names += sorted(glob.glob(os.path.join(base, '**', 'libnvrtc.so*'), recursive=True))
    for name in reversed(names):
        try:
            folder = os.path.dirname(name)                # nvrtc-builtins is loaded from there
            if hasattr(os, 'add_dll_directory'):
                os.add_dll_directory(folder)
            os.environ['PATH'] = folder + os.pathsep + os.environ.get('PATH', '')
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise SystemExit('NVRTC not found (CUDA toolkit)')


def compile_source(nvrtc, source: str, name: str, arch: str) -> str:
    """'' when the source compiles, else the compiler log."""
    program = ctypes.c_void_p()
    nvrtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), f'{name}.cu'.encode(), 0, None, None)
    options = [f'--gpu-architecture={arch}'.encode(), b'--std=c++14']
    array = (ctypes.c_char_p * len(options))(*options)
    result = nvrtc.nvrtcCompileProgram(program, len(options), array)
    size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
    log = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetProgramLog(program, log)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
    text = log.value.decode(errors='replace').strip()
    if result:
        return text or f'error {result}'
    return ''


def all_sources() -> dict:
    """Every fused kernel of the program, per line type: ``{label: (kernel name, source)}``."""
    import numpy as np

    import fused_cuda
    import gpu_line
    import inference_engine
    out = {}
    for dtype in (np.float32, np.float64, np.uint16):
        tag = np.dtype(dtype).name
        for name in fused_cuda.SOURCES:
            out[f'{name}[{tag}]'] = (name, fused_cuda.source(name, dtype))
        xgb = (inference_engine._XGB_LINE.replace('@LINE_T@', inference_engine._LINE_CTYPES[np.dtype(dtype)])
               .replace('@MAX_CLASSES@', str(inference_engine._XGB_MAX_CLASSES)))
        out[f'xgb_line[{tag}]'] = ('xgb_line', xgb)
    for label, (name, text) in gpu_line.kernel_sources().items():
        out[label] = (name, text)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--arch', default='compute_87')
    args = parser.parse_args()
    nvrtc = _library()
    failed = 0
    for label, (name, text) in all_sources().items():
        log = compile_source(nvrtc, text, name, args.arch)
        print(f"{'FAIL' if log else 'ok  '} {label}" + (f"\n{log}" if log else ''))
        failed += bool(log)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
