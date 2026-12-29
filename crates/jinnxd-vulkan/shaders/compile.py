#!/usr/bin/env python3
"""Rebuild the checked-in SPIR-V of the GLSL here with the system shaderc C API.

Usage: compile.py DIRECTORY...

A line #include "PATH" stands for the text of that file, beside the source.
"""
import ctypes as c
import re
import sys
from pathlib import Path

STAGES = {'.vert': 0, '.frag': 1, '.comp': 2}
lib = c.CDLL('libshaderc_shared.so.1')
lib.shaderc_compiler_initialize.restype = c.c_void_p
lib.shaderc_compile_into_spv.argtypes = [c.c_void_p, c.c_char_p, c.c_size_t, c.c_int, c.c_char_p, c.c_char_p, c.c_void_p]
lib.shaderc_compile_into_spv.restype = c.c_void_p
for name, result_type in [('get_compilation_status', c.c_int), ('get_length', c.c_size_t), ('get_bytes', c.c_void_p), ('get_error_message', c.c_char_p)]:
    function = getattr(lib, 'shaderc_result_' + name)
    function.argtypes = [c.c_void_p]
    function.restype = result_type
lib.shaderc_result_release.argtypes = [c.c_void_p]
lib.shaderc_compiler_release.argtypes = [c.c_void_p]


def expanded(path):
    """The source at `path` with the files it includes in place."""
    return re.sub(rb'(?m)^#include "(.+)"\n', lambda match: expanded(path.parent / match[1].decode()), path.read_bytes())


if len(sys.argv) < 2:
    sys.exit(__doc__)
paths = [path for directory in sys.argv[1:] for path in sorted(Path(directory).iterdir()) if path.suffix in STAGES]
compiler = lib.shaderc_compiler_initialize()
try:
    for path in paths:
        source = expanded(path)
        result = lib.shaderc_compile_into_spv(compiler, source, len(source), STAGES[path.suffix], str(path).encode(), b'main', None)
        try:
            if lib.shaderc_result_get_compilation_status(result):
                raise RuntimeError(lib.shaderc_result_get_error_message(result).decode())
            path.with_suffix(path.suffix + '.spv').write_bytes(c.string_at(lib.shaderc_result_get_bytes(result), lib.shaderc_result_get_length(result)))
        finally:
            lib.shaderc_result_release(result)
finally:
    lib.shaderc_compiler_release(compiler)
