import os

from setuptools import Extension, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME, include_paths

# PyTorch ships pybind11. The CPU planner needs only its headers, no CUDA runtime.
extensions = [Extension(
    "replicapace_planner", ["csrc/planner.cpp"], include_dirs=include_paths(),
    language="c++", extra_compile_args=["-O3", "-ffp-contract=off"],
)]
if CUDA_HOME and os.getenv("REPLICAPACE_CPU_ONLY") != "1":
    extensions.append(CUDAExtension(
        "replicapace_cuda", ["csrc/p2p_swapper.cu", "csrc/indexed_swiglu.cu"],
        libraries=["cublas"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
    ))

setup(
    name="replicapace",
    packages=["ReplicaPace"],
    package_data={"ReplicaPace": ["EPLB_LICENSE"]},
    ext_modules=extensions,
    cmdclass={"build_ext": BuildExtension},
)
