"""Mojo on Apple GPUs: stub (not runnable on this machine).

Tried (2026-12-09, separate venv .venv-mojo, pip `mojo` 1.2.0 + `modular` 26.7.0):
  * `modular/bin/gpu-query` sees the GPU ("name: Apple M4 ... max_shared_memory_per_block: 32KB").
  * The upstream example max/examples/gpu-functions/vector_addition.mojo
    (`mojo run`) fails at kernel compile time:
        error: Metal Compiler failed to compile metallib. Please submit a bug report.
        xcrun: error: unable to find utility "metal", not a developer tool or in PATH
  Mojo lowers GPU kernels to AIR and links a .metallib with Apple's offline
  Metal toolchain (`xcrun -sdk macosx metal`), which needs full Xcode plus
  `xcodebuild -downloadComponent MetalToolchain`. This Mac only has the
  Command Line Tools (`xcodebuild` reports: "tool 'xcodebuild' requires Xcode,
  but active developer directory '/Library/Developer/CommandLineTools' is a
  command line tools instance"), and there is no runtime-source-compile path to
  fall back on (unlike numba-metal / TileLang, which go through
  MTLDevice.newLibraryWithSource). Installing Xcode + the Metal toolchain is a
  system change left to the user.
"""

from arena.backends.base import UnavailableBackend

REASON = (
    "Mojo 1.2.0 / modular 26.7.0 cannot build Apple-GPU kernels here: "
    "'error: Metal Compiler failed to compile metallib' / "
    "'xcrun: error: unable to find utility \"metal\", not a developer tool or in PATH'. "
    "Needs full Xcode + `xcodebuild -downloadComponent MetalToolchain` (only Command Line Tools installed)."
)

BACKEND = UnavailableBackend("mojo", "Mojo (Apple GPU via DeviceContext)", REASON)
