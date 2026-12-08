"""aarch64 port of MPlib v0.2.1 build: drop x86-only clang (docstrings are committed)."""

import re
from pathlib import Path

d = Path("docker/Dockerfile")
s = d.read_text()
s, n = re.subn(
    r"RUN yum-config-manager --add-repo=https://buildlogs\.centos\.org/c7-llvm-toolset-11\.0\.x86_64.*?yum clean all\n",
    "# aarch64 port: x86-only clang step removed; pybind/docstring headers are pre-generated\n",
    s,
    flags=re.S,
)
assert n == 1, "clang step not found"
d.write_text(s)

c = Path("CMakeLists.txt")
s = c.read_text()
assert "pybind11_mkdoc ALL" in s and "add_dependencies(pymp pybind11_mkdoc)" in s
s = s.replace("pybind11_mkdoc ALL", "pybind11_mkdoc").replace(
    "add_dependencies(pymp pybind11_mkdoc)",
    "# add_dependencies(pymp pybind11_mkdoc)  # aarch64 port: use committed docstrings",
)
c.write_text(s)
print("patched")
