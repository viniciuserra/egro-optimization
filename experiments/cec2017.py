"""Functions of the CEC 2017 competition, computed by the C code of the organizers.

The organizers do not state a license for the code, so this repository does not contain it. The first
use downloads the archive from their repository, checks its SHA-256, and compiles it with the C++
compiler of the system: the one in the environment variable ``CXX``, or ``g++``, or ``clang++``::

    from cec2017 import Function

    f = Function(21, dim=10)          # F21 in ten variables
    error = f(x) - f.optimum

The numbers are the official ones, F1 and F3 to F30, because the organizers withdrew F2. Every variable
is limited to [-100, 100], and the minimum of F_i is 100 i. Running this file builds the code and checks
the value of every function at its optimum::

    python experiments/cec2017.py
"""
import ctypes
import hashlib
import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

import numpy as np

SOURCE = ("https://raw.githubusercontent.com/P-N-Suganthan/CEC2017-BoundContrained/"
          "2c54cad22f015e803edb09ea86d4c961f5bab644/CEC17_fast_pow-C%2B%2B.zip")
SHA256 = "51e7f55dc5cddf263ec128771dee1db6a2d0e2816b3d650160eb51960f269a1e"
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cec2017_code")
LIBRARY = os.path.join(FOLDER, "cec2017.dll" if sys.platform == "win32" else "cec2017.so")

FUNCTIONS = (1, *range(3, 31))
DIMS = (10, 30, 50, 100)
BOUNDS = (-100.0, 100.0)
GROUPS = {"unimodal": (1, 3), "simple multimodal": tuple(range(4, 11)), "hybrid": tuple(range(11, 21)),
          "composition": tuple(range(21, 31))}

# The file of the organizers is included without any change. It opens the data files by a relative path,
# so the macro below redirects the calls to the folder of the archive.
WRAPPER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

double *OShift = NULL, *M = NULL, *y = NULL, *z = NULL, *x_bound = NULL;
int ini_flag = 0, n_flag = 0, func_flag = 0, *SS = NULL;
static char folder[4096] = "";

static FILE *open_data(const char *name, const char *mode)
{
    char path[8192];
    snprintf(path, sizeof path, "%s%s", folder, name);
    FILE *file = fopen(path, mode);
    if (file == NULL) {
        fprintf(stderr, "cec2017: missing data file %s\n", path);
        abort();
    }
    return file;
}

#define fopen open_data
#include "cec17_test_func.cpp"
#undef fopen

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

EXPORT void set_folder(const char *path)
{
    snprintf(folder, sizeof folder, "%s", path);
    ini_flag = 0;
}

EXPORT double evaluate(double *x, int dim, int number)
{
    double value;
    cec17_test_func(x, &value, dim, 1, number);
    return value;
}

EXPORT void transformation(double *x, double *shift, double *rotation, int dim, int number)
{
    double value;
    cec17_test_func(x, &value, dim, 1, number);
    memcpy(shift, OShift, dim * sizeof(double));
    memcpy(rotation, M, (size_t)dim * dim * sizeof(double));
}
"""

_library = None


def build(force=False):
    """Download and compile the code of the organizers, unless this was done before."""
    if os.path.exists(LIBRARY) and not force:
        return LIBRARY
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("The CEC 2017 functions need a C++ compiler. Install g++ or clang++, or set CXX.")
    print("downloading", SOURCE)
    with urllib.request.urlopen(SOURCE, timeout=120) as answer:
        archive = answer.read()
    if hashlib.sha256(archive).hexdigest() != SHA256:
        raise RuntimeError("The archive of the organizers is not the one used in the paper: the SHA-256 differs.")
    os.makedirs(os.path.join(FOLDER, "input_data"), exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        for name in files.namelist():
            base = os.path.basename(name)
            if "/input_data/" in name and base:
                target = os.path.join(FOLDER, "input_data", base)
            elif base == "cec17_test_func.cpp":
                target = os.path.join(FOLDER, base)
            else:
                continue
            with open(target, "wb") as handle:
                handle.write(files.read(name))
    with open(os.path.join(FOLDER, "wrapper.cpp"), "w", encoding="ascii") as handle:
        handle.write(WRAPPER)
    options = ["-O2", "-ffp-contract=off", "-w", "-shared"]           # no fused operations: same result in every machine
    options += ["-static"] if sys.platform == "win32" else ["-fPIC"]
    if sys.platform == "darwin":                                      # macOS has no malloc.h
        with open(os.path.join(FOLDER, "malloc.h"), "w", encoding="ascii") as handle:
            handle.write("#include <stdlib.h>\n")
        options.append("-I.")
    temporary = "building_" + os.path.basename(LIBRARY)
    if subprocess.run([compiler, *options, "-o", temporary, "wrapper.cpp"], cwd=FOLDER).returncode:
        raise RuntimeError(f"{compiler} did not compile the CEC 2017 code; its messages are above. "
                           "The environment variable CXX selects another compiler.")
    os.replace(os.path.join(FOLDER, temporary), LIBRARY)
    return LIBRARY


def _load():
    global _library
    if _library is None:
        library = ctypes.CDLL(build())
        library.set_folder.argtypes, library.set_folder.restype = [ctypes.c_char_p], None
        library.evaluate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        library.evaluate.restype = ctypes.c_double
        library.transformation.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int]
        library.transformation.restype = None
        library.set_folder((FOLDER + os.sep).encode("mbcs" if sys.platform == "win32" else sys.getfilesystemencoding()))
        _library = library
    return _library


class Function:
    """One function of the competition. Calling it returns the value, and ``optimum`` is the minimum."""

    def __init__(self, number, dim):
        if number not in FUNCTIONS:
            raise ValueError(f"The functions are F1 and F3 to F30; got F{number}.")
        if dim not in DIMS:
            raise ValueError(f"dim must be one of {DIMS}; got {dim}.")
        self.number, self.dim, self.optimum = int(number), int(dim), 100.0 * number
        self._evaluate = _load().evaluate

    def __call__(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"The point must have {self.dim} values; got an array with shape {x.shape}.")
        return self._evaluate(x.ctypes.data, self.dim, self.number)

    def transformation(self):
        """Shift vector and rotation matrix. For the composition functions, those of the first component."""
        origin, shift, rotation = np.zeros(self.dim), np.empty(self.dim), np.empty((self.dim, self.dim))
        _load().transformation(origin.ctypes.data, shift.ctypes.data, rotation.ctypes.data, self.dim, self.number)
        return shift, rotation

    def gradient(self):
        """Exact gradient, as a function of the point. Available for F1 (Bent Cigar) and F3 (Zakharov)."""
        shift, rotation = self.transformation()
        if self.number == 1:
            scale = np.r_[2.0, np.full(self.dim - 1, 2e6)]
            return lambda x: rotation.T @ (scale * (rotation @ (x - shift)))
        if self.number == 3:
            weight = 0.5 * np.arange(1, self.dim + 1)

            def gradient(x):
                z = rotation @ (x - shift)
                s = float(weight @ z)
                return rotation.T @ (2.0 * z + (2.0 * s + 4.0 * s ** 3) * weight)

            return gradient
        raise ValueError("The exact gradient is available for F1 and F3.")


def check(dims=(10, 30, 50)):
    """Largest difference between the value at the known optimum and 100 i, over the functions and dimensions."""
    worst = 0.0
    for dim in dims:
        for number in FUNCTIONS:
            f = Function(number, dim)
            shift, rotation = f.transformation()
            optimum = shift + np.linalg.solve(rotation, np.ones(dim)) if number == 9 else shift     # F9: z = 1 there
            worst = max(worst, abs(f(optimum) - f.optimum))
    return worst


if __name__ == "__main__":
    print("library:", build())
    print(f"largest difference at the optimum of the {len(FUNCTIONS)} functions, d = 10, 30, and 50: {check():.1e}")
