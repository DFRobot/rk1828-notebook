# -*- coding: utf-8 -*-
"""Host-platform helpers for the rk3576 branch.

This branch runs on an **RK3576 board as the PCIe host**; the accelerator is
still the RK1828 card. Models stay RKNN3 (``.rknn`` + ``.weight``).
"""
import platform

# Preferred C++ demo archive names shipped next to models on Hugging Face
# (or placed manually after building rknn3-model-zoo).
_DEMO_ARCHIVES = {
    "aarch64": ("demo_aarch64.tar.gz", "demo_rk3576_aarch64.tar.gz"),
    "x86_64": ("demo_x86_64.tar.gz",),
}


def host_arch():
    """Normalized host CPU arch: aarch64 | x86_64 | <raw>."""
    m = platform.machine().lower()
    if m in ("aarch64", "arm64"):
        return "aarch64"
    if m in ("x86_64", "amd64"):
        return "x86_64"
    return m


def demo_archive_names(arch=None):
    """Ordered candidate tarball basenames for prebuilt model-zoo demos."""
    arch = arch or host_arch()
    return list(_DEMO_ARCHIVES.get(arch, (f"demo_{arch}.tar.gz",)))


def remap_demo_remote(remote_path, arch=None):
    """Map a remote/local demo_*.tar.gz path onto the host-preferred name."""
    arch = arch or host_arch()
    base = remote_path.replace("\\", "/").split("/")[-1]
    if not (base.startswith("demo_") and base.endswith(".tar.gz")):
        return remote_path
    preferred = demo_archive_names(arch)[0]
    parent = remote_path.replace("\\", "/").rsplit("/", 1)
    if len(parent) == 1:
        return preferred
    return f"{parent[0]}/{preferred}"


def remap_demo_files(files, arch=None):
    """Rewrite FILES tuples so demo archives match the host arch."""
    arch = arch or host_arch()
    out = []
    for repo, remote, local in files:
        new_remote = remap_demo_remote(remote, arch)
        new_local = remap_demo_remote(local, arch)
        out.append((repo, new_remote, new_local))
    return out


def check_host(strict_aarch64=True):
    """Print host info; optionally warn/raise if not aarch64."""
    arch = host_arch()
    print(f"Host machine: {platform.machine()}  ({platform.platform()})")
    print(f"Normalized arch: {arch}")
    print("Branch target: RK3576 aarch64 host + RK1828 PCIe accelerator")
    if strict_aarch64 and arch != "aarch64":
        raise RuntimeError(
            "This rk3576 branch expects an aarch64 RK3576 board as host. "
            "Use the master branch on an x86_64 PC, or run on the board.")
    return arch
