"""Builds the C++ range coder into latentzip._coder. Everything else is in pyproject.toml."""

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(ext_modules=[Pybind11Extension(
    "latentzip._coder",
    ["coder/bindings.cpp", "coder/range_coder.cpp"],
    depends=["coder/range_coder.h"],
    cxx_std=17,
    extra_compile_args=["-O2"],
)])
