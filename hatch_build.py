"""Wheel build hook: compile rust/gs-gyro and ship it inside the package, so Sony gyro works from a wheel.

The binary goes to gigsteady/_bin/gs-gyro and makes the wheel platform-specific (py3-none-<platform>); it doesn't
depend on the Python version. Editable installs (uv sync) skip it: gigsteady.gyro.cache finds the checkout's
rust/gs-gyro/target/release/gs-gyro instead. GIGSTEADY_NO_GYRO=1 builds a wheel without the binary (gyro off).
"""
from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

MACOS_MIN = "11.0"


class GyroBuildHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name != "wheel" or version == "editable" or os.environ.get("GIGSTEADY_NO_GYRO") == "1":
            return
        crate = Path(self.root) / "rust" / "gs-gyro"
        env = {k: v for k, v in os.environ.items() if k not in ("CARGO_TARGET_DIR", "CARGO_BUILD_TARGET")}
        env["MACOSX_DEPLOYMENT_TARGET"] = MACOS_MIN
        try:
            host = subprocess.run(["rustc", "-vV"], env=env, capture_output=True, text=True, check=True).stdout
            if platform.system() != "Darwin" or "host: aarch64-apple-darwin" not in host:
                raise RuntimeError("gigsteady wheels are built on Apple Silicon macOS with the aarch64-apple-darwin "
                                   "Rust toolchain; set GIGSTEADY_NO_GYRO=1 to build without the gyro reader")
            subprocess.run(["cargo", "build", "--release", "--locked", "--target-dir", str(crate / "target")],
                           cwd=crate, env=env, check=True)
        except FileNotFoundError as e:
            raise RuntimeError("building the gigsteady wheel needs Rust (https://rustup.rs) for the gyro reader; "
                               "set GIGSTEADY_NO_GYRO=1 to build without it") from e
        exe = crate / "target" / "release" / "gs-gyro"
        build_data["force_include"][str(exe)] = "gigsteady/_bin/gs-gyro"
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-macosx_{MACOS_MIN.replace('.', '_')}_arm64"   # Apple Silicon only
