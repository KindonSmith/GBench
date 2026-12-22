# KernelBench on the RX 7900 XTX: Plan Review and Corrections

Reviewed 2026-12-22. This document corrects the HIP port plan and should be read alongside it. Any file not mentioned here stands as originally written.

**Naming:** the original plan calls the project KernelBench. It is now GBench, so read `kernelbench` as `gbench` and `kernelbench_native` as `gbench_native` throughout this document.

## 1. Verdict

The project is sound: a small harness, a ladder of kernels, and an empirical roofline are a good fit for this card. The plan should not be implemented as written, though, for four reasons:

1. **The central porting claim is backwards.** HIP uses 32-lane wavefronts on gfx1100, not 64. The change made to accommodate 64 lanes introduces a bug that makes the default reduction return half the correct sum.
2. **The build file does not suit Windows.** It relies on CMake's HIP language, which AMD does not support there, and its `gfx1100` default is set too late to take effect.
3. **CI will fail** on its import check, because that check queries a GPU the runner does not have.
4. **The roofline has no data.** Both benchmarks pass `0.0` for FLOPs, so every kernel would plot at zero.

The plan assumes Linux. **This project will run on Windows, with no second partition**, so the build, tools and commands below are written for Windows.

**How this was checked:** by reading the code, comparing it with AMD, CMake and pybind11 sources (section 9), and inspecting the installed HIP SDK files. Nothing was compiled or run. Section 8 lists what still needs testing.

## 2. Platform: Windows

### What works and what is lost

| Need | On Windows |
|---|---|
| HIP kernels on the 7900 XTX | Supported |
| rocBLAS, hipBLASLt | Installed, with gfx1100 kernel files present |
| rocWMMA | Installed |
| Wavefront occupancy and instruction timing | Radeon GPU Profiler. HIP profiling is supported on Windows 11 but **not** on Linux, where it handles Vulkan only |
| Debugger | `rocgdb`, included in the SDK |
| PyTorch baseline | Supported by AMD for inference, Python 3.12 only |
| `rocprofv3` hardware counters | **Not available** |
| MIOpen, Triton | **Not available** natively |

The real loss is `rocprofv3`. The core project does not depend on it: timings come from HIP events, operation counts are worked out by hand, and the roofline ceilings are measured by the project itself. Use Radeon GPU Profiler to explain *why* a kernel is slow.

**WSL2 is an optional extra.** It runs Linux inside Windows without partitioning, and AMD supports the 7900 XTX there. It is worth adding only if Triton is needed. Do not mix WSL2 and native Windows results in one chart. Whether `rocprofv3` works under WSL2 was not established.

### Setup

| Item | Found on this machine | Action |
|---|---|---|
| HIP SDK | 7.2 | Keep it, and treat 7.2 as the pinned version |
| Visual Studio | 2022 Community | Confirm that "Desktop development with C++" is installed |
| Python | Only the `WindowsApps` entry, which may just be a Store shortcut | Install Python 3.12 from python.org |
| CMake, Ninja | Not on the `PATH` | Install with `pip`, as below |
| GPUs | Device 0 is the integrated GPU (gfx1036); device 1 is the 7900 XTX (gfx1100) | Set `HIP_VISIBLE_DEVICES` to 1. The 7900 XTX then appears to programs as device 0 |

From "Developer PowerShell for VS 2022", in the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install cmake ninja

$env:CXX = Join-Path $env:HIP_PATH 'bin\clang++.exe'
$env:CMAKE_PREFIX_PATH = $env:HIP_PATH
$env:CMAKE_GENERATOR = 'Ninja'

$env:HIP_VISIBLE_DEVICES = '1'   # hipInfo: 0 = integrated gfx1036, 1 = 7900 XTX

pip install -v -e .
python -m kernelbench run --kernel all
```

If `hipInfo` is not found, run it from the SDK's `bin` folder. Ignore the plan's `HSA_*` variables, `/opt/rocm` paths and `rocminfo`, which are Linux-specific.

### Loading DLLs

Python does not search the `PATH` for DLLs that a compiled module needs. The HIP runtime is often found anyway because the graphics driver installs it, but rocBLAS will not be. Add this to `kernelbench/__init__.py`, which the plan lists as unchanged:

```python
import os

if os.name == "nt" and "HIP_PATH" in os.environ:
    os.add_dll_directory(os.path.join(os.environ["HIP_PATH"], "bin"))
```

## 3. Errors that must be fixed

### 3.1 Wavefront size is 32, not 64

**The plan says** gfx1100 has 64-lane wavefronts and that CDNA and NVIDIA have 32.

**Correct:** RDNA3 hardware can run either width, but AMD's HIP documentation states that `warpSize` is 64 on gfx9 (which includes CDNA) and 32 on gfx10 and above, and that HIP does not support 64 on gfx10 and above.

| Target | `warpSize` in HIP | Wavefronts per 256-thread block |
|---|---|---|
| NVIDIA | 32 | 8 |
| RDNA3 (gfx1100) | **32** | **8** |
| CDNA (MI100 to MI350) | **64** | **4** |

Consequences:

- The original CUDA reduction's 32-lane assumption is valid on this card. It would break on CDNA.
- Using `warpSize` is still good practice for portability, but it is not an RDNA3 fix.
- The "32-vs-64 lane bug" in the tooling table and the "4 wavefronts, not 8" note should both be removed.
- Replacing `__shfl_down_sync` is optional. The `_sync` forms are on by default from ROCm 7.0 and take a 64-bit mask.

### 3.2 The reduction returns half the correct answer

`reduce_final` is launched with 64 threads "= one gfx1100 wavefront". With 32 lanes that is two wavefronts. `__shfl_down` only works within a wavefront, so lane 0 never sees the values held by threads 32 to 63.

| `blocks` | Fraction of the correct sum |
|---|---|
| 32 or fewer | 1 |
| 48 | 2/3 |
| 64 | 1/2 |
| **256 (default)** | **1/2** |

The `correct` flag would catch this, because the relative error is 0.5.

**Fix:** delete `reduce_final` and reuse `reduce_partials`, which already combines several wavefronts correctly at either width.

```cpp
void launch_reduce(const float* in, float* partials, float* out,
                   int n, int blocks, int threads, hipStream_t stream) {
    reduce_partials<<<blocks, threads, 0, stream>>>(in, partials, n);
    reduce_partials<<<1, 256, 0, stream>>>(partials, out, blocks);
}
```

Replace the comment at the top of the file with:

```cpp
// warpSize is 32 on gfx10+ and NVIDIA, 64 on gfx9/CDNA.
```

### 3.3 The build file does not suit Windows

- **Unsupported language mode.** `project(... HIP)` uses CMake's HIP language, which AMD lists as unsupported on Windows. The supported route is to compile the kernels as C++ with the SDK's Clang and link `hip::device`, which adds the HIP and GPU target flags.
- **The gfx1100 setting is ignored.** `project(... HIP)` defines `CMAKE_HIP_ARCHITECTURES` itself, so the plan's later `if(NOT DEFINED ...)` never runs. The replacement setting is `GPU_TARGETS`, which must come before `find_package(hip)`. Otherwise the SDK targets every GPU it detects, possibly including the integrated one.
- **`-lineinfo` is an `nvcc` option.** Clang reads it as a request to link a library called `ineinfo`.
- **There is no install rule.** With a `scikit-build-core` package, the compiled module would be built but not installed.

**Corrected file:**

```cmake
cmake_minimum_required(VERSION 3.24)
project(kernelbench LANGUAGES CXX)

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(FATAL_ERROR "Set CXX to the clang++ shipped with ROCm / the HIP SDK")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Must precede find_package(hip), which otherwise targets every detected GPU.
set(GPU_TARGETS gfx1100 CACHE STRING "AMD GPU targets")
message(STATUS "GPU targets: ${GPU_TARGETS}")

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(hip CONFIG REQUIRED)

set(KERNELS
  csrc/kernels/vector_add.hip
  csrc/kernels/reduction.hip
)
set_source_files_properties(${KERNELS} PROPERTIES LANGUAGE CXX)

# Separate target so that hip::device's "-x hip" does not reach bindings.cpp.
add_library(kb_kernels OBJECT ${KERNELS})
set_target_properties(kb_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(kb_kernels PRIVATE csrc)
target_compile_options(kb_kernels PRIVATE -O3 -gline-tables-only)
target_link_libraries(kb_kernels PRIVATE hip::device)

pybind11_add_module(kernelbench_native NO_EXTRAS csrc/bindings.cpp)
target_include_directories(kernelbench_native PRIVATE csrc)
target_compile_options(kernelbench_native PRIVATE -O3)
target_link_libraries(kernelbench_native PRIVATE kb_kernels hip::host)

install(TARGETS kernelbench_native DESTINATION .)
```

The same file should also build on Linux with ROCm's Clang, which is what CI uses.

### 3.4 CI fails without a GPU

`device_info()` throws when no device is present, so the import check fails on a hosted runner. Import the module without calling it:

```yaml
    container: rocm/dev-ubuntu-24.04:<pinned-tag>
    env:
      CMAKE_PREFIX_PATH: /opt/rocm
      CXX: /opt/rocm/llvm/bin/clang++
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install
        run: pip install -v -e .
      - name: Import check
        run: python -c "import kernelbench_native"
```

Choose a ROCm 7.2 container tag to match the installed SDK, and confirm that the build log prints `GPU targets: gfx1100`. Keep `setup-python`: Ubuntu 24.04 blocks system-wide `pip install` by default, so the plan's fallback of using the container's interpreter would need a virtual environment.

This CI job runs on Linux, so it catches compile errors but does not prove the Windows build works. The local build remains the real check.

### 3.5 Every kernel reports zero GFLOPS

Both `bench(...)` calls pass `0.0` for FLOPs. Pass the real counts:

| Kernel | FLOPs | Bytes | FLOPs per byte |
|---|---|---|---|
| `vector_add` | `n` | `12n` | 0.083 |
| `reduce` | `n - 1` | `4n` | 0.25 |

```cpp
// bench_vector_add
warmup, iters, 3.0 * static_cast<double>(bytes), static_cast<double>(n), flush_l2);
// bench_reduce
warmup, iters, static_cast<double>(bytes), static_cast<double>(n) - 1.0, flush_l2);
```

### 3.6 Bandwidth is mislabelled, and wrong for other cards

- The 7900 XTX uses **GDDR6**, not HBM.
- The plan says the device query supplies peak bandwidth. It returns a hard-coded datasheet figure, so it must not be described as measured.
- The name check gives the 7900 XT the XTX's 960 GB/s.
- The fallback formula uses a multiplier of 2. GDDR6 transfers 16 bits per pin per base clock, so a reported clock of about 1250 MHz would give 120 GB/s instead of 960.

```cpp
    // Datasheet values; 0 means unknown.
    if (d.name.find("7900 XTX") != std::string::npos)      d.peak_bw_gbps = 960.0;
    else if (d.name.find("7900 XT") != std::string::npos)  d.peak_bw_gbps = 800.0;
    else if (d.name.find("7900 GRE") != std::string::npos) d.peak_bw_gbps = 576.0;
```

`run.py` must handle 0 if it computes a percentage of peak.

### 3.7 Troubleshooting advice that will mislead

| Plan says | Correction |
|---|---|
| Set `HSA_OVERRIDE_GFX_VERSION=11.0.0` if the architecture is rejected | This is a Linux setting, and this card already is 11.0.0. Check `GPU_TARGETS` and `HIP_VISIBLE_DEVICES` instead. |
| If stuck near 100 GB/s, check for a generic build target | A wrong target normally fails to load rather than running slowly. Check that the discrete GPU is selected, then array size, launch configuration and memory clock. |

## 4. Weaknesses in the measurements

These would not stop the project running, but they affect whether the results can be defended.

| Issue | Why it matters | Change |
|---|---|---|
| **96 MB Infinity Cache is ignored** | The plan only considers the 6 MB L2. Arrays that fit in Infinity Cache measure cache, not GDDR6. | Use at least 256 MB *per array* for the bandwidth ceiling, and sweep sizes to show the cache steps. |
| **Cache flush may affect the timing** | The flush is queued just before the timer starts, and leaves modified data that the timed kernel may have to evict. | Synchronise after flushing, compare with and without the flush, and skip it for very large arrays. |
| **Matmul used as peak FLOPS** | A rocBLAS result is an achieved rate, not a ceiling. A better kernel could plot above the roof. | Use a multiply-add loop held in registers as the ceiling, and plot rocBLAS as a point. |
| **One FLOPS roof for all precisions** | FP16 and FP32 have different limits. | Draw a separate roof for each. |
| **61 TFLOPS quoted without context** | It assumes dual-issue on every cycle. Without dual-issue the figure is about 31. | Quote it as a datasheet number and state the assumption. |
| **Reduction test uses all ones** | It cannot distinguish a skipped element from one counted in its place. | Use `1 + i % 8`, compute the expected sum on the host, and include sizes such as 1, 1000 and 1,000,003. |
| **`vector_add` test is weak at large sizes** | Above 2^24, adding 1 to a float index often changes nothing, so a plain copy could pass. | Use small repeating values for both inputs. |
| **Device 0 is hard-coded** | This machine has two AMD GPUs. | Set `HIP_VISIBLE_DEVICES`, and print the name and architecture on every run. |
| **`ROCM_VERSION` is not normally set** | The JSON would usually record "unknown". | Return `hipRuntimeGetVersion()` from `device_info()`, and record the driver version too. |
| **The card may also drive the display** | Desktop activity adds noise. | Close other GPU applications, or connect the display to the integrated GPU. |
| **Windows resets a GPU that stops responding** | By default the limit is about two seconds, so one very long kernel can crash the run. | Keep each kernel launch well under a second, and split long ceiling tests into several launches. |

The plan also claims its roofline is "exactly what `rocprof-compute` would have done". That tool reads hardware counters, while this project counts operations by hand. The manual method is valid for simple kernels, but the write-up should describe it accurately.

Smaller code points:

- Reject `iters < 1`, `n < 1` and `threads > 1024` in the bindings. Zero iterations currently reads from an empty list.
- GPU buffers leak if a call throws part-way through. A small owning wrapper would fix this.
- `cu_count` reports 48 on this card, not 96 (confirmed with `hipInfo`), because RDNA pairs compute units. Label it accordingly.
- Do not use `clock()` or `clock64()` inside kernels. AMD documents them as unreliable on RDNA3.

## 5. Corrected tooling table (Windows)

| Job | Use | Notes |
|---|---|---|
| Compile | CMake and Ninja with the SDK's `clang++` | See section 3.3. |
| Identify the GPU | `hipInfo`, `amdgpu-arch` | These replace `rocminfo`. |
| Port CUDA to HIP | By hand, or `hipify-clang` | The SDK's `bin` folder has no `hipify-perl`, and `hipify-clang` needs CUDA headers. The plan's two kernels are already ported. |
| Kernel timings | HIP events in the harness | |
| Hardware counters, PC sampling | **Not available** | `rocprofv3` is not in the Windows SDK. AMD lists PC sampling for Instinct GPUs only. |
| Wavefront occupancy, instruction timing | Radeon GPU Profiler with Radeon Developer Panel | Main tool for explaining results. |
| Roofline | Own microbenchmarks | `rocprof-compute` now supports some RDNA3-family Ryzen APUs, so "CDNA only" is out of date, but the 7900 XTX is still not listed. |
| Live monitoring | AMD Software: Adrenalin Edition | Watch clocks, power and temperature. Replaces `rocm-smi` and `amdgpu_top`. |
| Debugging | `rocgdb`, `HIP_LAUNCH_BLOCKING=1`, `AMD_SERIALIZE_KERNEL=3` | Drop valgrind (Linux only) and `--check`, which does not correspond to a known tool option. |
| Assembly | `hipcc -S --offload-device-only --offload-arch=gfx1100` | Without the device-only flag, host code is included. |
| Library baselines | rocBLAS, hipBLASLt, rocWMMA | HIP has no built-in matrix functions, so WMMA needs rocWMMA or compiler intrinsics. |
| PyTorch baseline | AMD's Windows build for ROCm 7.2, not the plan's Linux `rocm6.4` wheel | Python 3.12 only. Check `torch.version.hip` as well as `torch.cuda.is_available()`. |
| Triton | WSL2 only | Drop it unless it becomes important. |
| WebGPU | Chrome or Edge | Uses Direct3D 12 on Windows. |

## 6. Gaps in the plan

- **Packaging:** `pip install -e .` needs a `pyproject.toml`, which appears in neither the new nor the unchanged files. If the first scaffold has one, remove any CUDA settings. If not, this is enough:

  ```toml
  [build-system]
  requires = ["scikit-build-core", "pybind11"]
  build-backend = "scikit_build_core.build"

  [project]
  name = "kernelbench"
  version = "0.1.0"
  requires-python = ">=3.12"

  [tool.scikit-build]
  cmake.build-type = "Release"
  wheel.packages = ["kernelbench"]
  ```

- **"Unchanged" web files:** the device keys are being renamed (`arch`, `cu_count`). If `web/*` reads the old names it will break. The plan also never says which two keys in `run.py` change.
- **Later stages have no design:** matmul, attention, WebGPU and roofline plotting are mentioned but have no files, interfaces or acceptance criteria.
- **No automated correctness tests:** checks run only as part of a benchmark. They should run separately, before any timing.
- **FlashAttention fork:** no repository is named. Identify it and check its licence and maintenance status before relying on it.

## 7. Revised order of work

Each stage should meet its exit condition before the next one starts.

| Stage | Work | Done when |
|---|---|---|
| 0. Setup | Install Python 3.12, CMake and Ninja; find the 7900 XTX's device number | `hipInfo` shows the 7900 XTX, and all tools run from one terminal |
| 1. Build | Apply sections 2, 3.3 and 3.4 | A clean install works on Windows, CI passes, and `device_info()` reports gfx1100 with a warp size of 32 |
| 2. Correctness | Apply section 3.2 and the stronger tests | Reductions pass for 1, 32, 48, 64, 256 and 1024 blocks and for uneven sizes |
| 3. Measurement | Fix FLOP counts and flushing; sweep array sizes | Repeat runs agree, and the cache steps are visible |
| 4. Roofline | Add bandwidth and FP32/FP16 ceiling benchmarks; capture one kernel in Radeon GPU Profiler | No kernel plots above its roof, and the profiler shows the HIP kernel |
| 5. Matmul | Naive, tiled, register-blocked, then rocWMMA | Every version matches rocBLAS output and is compared at the same precision |
| 6. Extensions | Attention, then WebGPU | Each has a short design before coding starts |

Stages 0 to 4 make a complete, publishable project by themselves. Treat 5 and 6 as extensions.

The plan's 700 to 900 GB/s estimate for `vector_add` is 73 to 94% of the datasheet figure. Treat it as a hypothesis to test, not a pass mark.

## 8. Still to be verified

| Item | How to check |
|---|---|
| Corrected code compiles and runs | Stages 1 and 2 |
| Half-sum bug | Run the original reduction with 256 blocks and expect a ratio of 0.5 |
| `hip::device` build works with pybind11 on Windows | Stage 1; this is the least certain part of the new build file |
| C++ workload and a real Python are installed | Stage 0 |
| Effect of the flush on timings | Compare no flush, flush, and flush with synchronisation |
| Radeon GPU Profiler captures a kernel launched from Python | Try it on `vector_add` before relying on it |
| Compute unit count and device order | Print the properties of every device |

The bandwidth figures for the three 7900 cards and the TFLOPS figures are datasheet values that were not rechecked against AMD's product pages.

## 9. Sources

- [HIP C++ language extensions](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html): `warpSize`, shuffle functions, RDNA3 timer warning
- [HIP porting guide](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html): lane masks, compiling host code
- [AMD GPU specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html): compute units and cache sizes
- [ROCm compatibility matrix](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html): operating systems and components
- [HIP SDK for Windows: supported components](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/conceptual/component-support.html): CMake HIP language, debugger, profiler
- [ROCm on Radeon: limitations](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/limitations/limitationsrad.html): PyTorch on Windows
- [ROCm on Radeon: WSL support](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html)
- [Radeon GPU Profiler](https://gpuopen.com/rgp/): supported GPUs, APIs and operating systems
- Installed SDK file `lib/cmake/hip/hip-config-amd.cmake`: `GPU_TARGETS` and `hip::device` behaviour
- [ROCm Compute Profiler compatibility](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/reference/compatible-accelerators.html)
- [PC sampling with rocprofv3](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-pc-sampling.html)
- [CMake HIP compiler detection](https://raw.githubusercontent.com/Kitware/CMake/master/Modules/CMakeDetermineHIPCompiler.cmake)
- [pybind11 CMake helpers](https://raw.githubusercontent.com/pybind/pybind11/master/tools/pybind11Common.cmake)
