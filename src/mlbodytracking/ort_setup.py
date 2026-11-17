"""ONNX Runtime CUDA/cuDNN DLL setup for Windows pip nvidia wheels.

ORT's CUDA provider needs cuDNN 9 / cuBLAS 12 DLLs. With pip nvidia wheels on
Windows the DLLs live in ``site-packages/nvidia/*/bin``, which LoadLibrary does
not search by default — they must be added (add_dll_directory + PATH) BEFORE the
first onnxruntime session is created. Discovered the hard way: a naive
``site.getsitepackages()[0]`` misses ``...\\Python310\\lib\\site-packages``.
"""

import glob
import os
import site

DEFAULT_CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"


def setup_cuda_dlls(cuda_bin: str | None = None) -> list[str]:
    """Register nvidia pip-wheel DLL dirs + CUDA toolkit bin. Idempotent."""
    dirs: list[str] = []
    for sp in list(site.getsitepackages()) + [site.getusersitepackages()]:
        dirs += glob.glob(os.path.join(sp, "nvidia", "*", "bin"))
        # TensorRT EP: pip tensorrt-cu12 wheels keep nvinfer_10.dll etc. in
        # site-packages/tensorrt_libs (ORT links against the TRT 10 ABI)
        dirs += glob.glob(os.path.join(sp, "tensorrt_libs"))
    dirs.append(cuda_bin or os.environ.get("MLBT_CUDA_BIN", DEFAULT_CUDA_BIN))

    added = []
    for d in dirs:
        if os.path.isdir(d):
            os.add_dll_directory(d)
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            added.append(d)
    return added
