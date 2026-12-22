# GBench: Project Plan

A GPU kernel benchmark suite for the Radeon RX 7900 XTX, written in HIP and driven from Python, on Windows.

This is a learning project, so the plan says what to build, what each stage teaches and how to know it works. It leaves the code to you. [PROJECT_REVIEW.md](PROJECT_REVIEW.md) has the reasoning behind these decisions, plus worked fixes to check yours against.

## 1. Goal

Answer one question with evidence: **how close can hand-written kernels get to what this GPU can do, and what limits them?**

The finished project will:

- run each kernel, check its answer, then time it
- measure the card's real bandwidth and compute limits
- plot every kernel against those limits on a roofline chart
- explain each result, using a profiler where needed

**Core scope:** vector add, reduction, ceiling benchmarks, roofline.
**Extensions:** matrix multiply, then attention, then WebGPU.
**Out of scope:** Linux, other GPUs, multiple GPUs, model training.

## 2. The hardware

| Property | Value | Source |
|---|---|---|
| Architecture | gfx1100 (RDNA3) | `hipInfo` |
| HIP device number | **1** (device 0 is the integrated GPU, gfx1036) | `hipInfo` |
| Wavefront size in HIP | **32** | `hipInfo` |
| Compute units | 96, reported by HIP as 48 pairs | AMD specifications, `hipInfo` |
| Largest thread block | 1024 | `hipInfo` |
| L2 cache | 6 MB | `hipInfo` |
| Infinity Cache | 96 MB | AMD specifications |
| Memory | 24 GB GDDR6, 384-bit | `hipInfo`, datasheet |
| Peak bandwidth | 960 GB/s | Datasheet |
| Peak FP32 / FP16 | about 61 / 123 TFLOPS | Datasheet; assumes ideal dual-issue |

Datasheet values are for comparison only. The roofline uses limits you measure.

## 3. Design

```mermaid
flowchart LR
    A[run.py<br/>options, output] --> B[bindings.cpp<br/>Python to C++]
    B --> C[bench_utils.h<br/>timing, statistics]
    B --> D[kernels/*.hip<br/>GPU code]
    A --> E[results/*.json]
    E --> F[roofline plot]
```

```text
GBench/
├── CMakeLists.txt
├── pyproject.toml
├── csrc/
│   ├── bench_utils.h
│   ├── bindings.cpp
│   ├── kernels.h
│   └── kernels/
│       ├── vector_add.hip
│       └── reduction.hip
├── learn/               Stage 1 practice programs
├── gbench/              the Python package
│   ├── __init__.py
│   ├── __main__.py
│   ├── run.py
│   └── plot.py
├── tests/
└── results/
```

| Decision | Choice | Why |
|---|---|---|
| Compiler | The HIP SDK's `clang++` | It compiles both the kernels and the Python bindings |
| CMake mode | C++ linked to `hip::device` | AMD does not support CMake's HIP language on Windows |
| GPU target | `GPU_TARGETS=gfx1100` | Stops the build from also targeting the integrated GPU |
| Timing | HIP events | They time the GPU rather than Python or the CPU |
| Profiler | Radeon GPU Profiler | `rocprofv3` is not available on Windows |
| Versions | HIP SDK 7.2, Python 3.12 | AMD's PyTorch for Windows, a later baseline, supports only 3.12 |

## 4. Rules for trustworthy results

1. **Correct before fast.** Never time a kernel that has not passed its test.
2. **Use inputs that expose mistakes.** All ones can hide a skipped or repeated element.
3. **Know which memory you are measuring.** Arrays under 96 MB may be served from Infinity Cache.
4. **Keep measured and datasheet numbers separate,** and label both.
5. **Report the median and the minimum** over at least 50 timed runs, after a warm-up.
6. **Save the context:** GPU name, driver, HIP version, array size and launch settings.
7. **Keep each launch well under a second.** Windows resets a GPU that stops responding.

## 5. Stages

Finish each stage's "Done when" before starting the next.

### Stage 0: Environment

**Learn:** how the compiler, SDK, Python and GPU fit together.

**Before you start:** install Python 3.12 from python.org, including the `py` launcher, and confirm that Visual Studio 2022 has "Desktop development with C++".

**Where to run commands:** open "Developer PowerShell for VS 2022" from the Start menu, then go to the project folder. Run every command in this plan from there.

```powershell
cd K:\Projects\CUDA\GBench
```

**Once only: create the environment**

```powershell
deactivate                          # only if the prompt shows (.venv)
Remove-Item -Recurse -Force .venv   # only if replacing an old .venv
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install cmake ninja
```

If PowerShell says running scripts is disabled, run this and activate again. It affects only the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**Every new terminal: activate and set variables**

```powershell
cd K:\Projects\CUDA\GBench
.\.venv\Scripts\Activate.ps1
$env:HIP_VISIBLE_DEVICES = '1'
$env:CXX = Join-Path $env:HIP_PATH 'bin\clang++.exe'
$env:CMAKE_PREFIX_PATH = $env:HIP_PATH
$env:CMAKE_GENERATOR = 'Ninja'
```

The last three are needed from Stage 2 onwards. All four are forgotten when the terminal closes.

**Check that it worked**

```powershell
python --version                    # 3.12.x
(Get-Command python).Source         # a path inside GBench\.venv
cmake --version
ninja --version
```

**When finished:** run `deactivate`, or close the terminal.

**What goes where:** `.venv` holds only Python and installed packages. Never put your own files in it, because it can be deleted and recreated at any time. If you use Git, add `.venv/` to `.gitignore`. Your Python code, including `__init__.py`, goes in `gbench/`:

```powershell
mkdir gbench
Move-Item __init__.py gbench\
```

**Why a `gbench` folder inside `GBench`?** The outer folder is the whole project: C++, tests, results and documents. The inner one is only the Python part, and its name is what you type in `import gbench` and `python -m gbench`. Python needs a folder with that name to import.

**Done when:** inside `.venv`, `python --version` prints 3.12, and `cmake --version` and `ninja --version` both work.

### Stage 1: One kernel, no Python

**Learn:** thread blocks, launching a kernel, moving data to and from the GPU.

#### What HIP is

HIP is not a separate language. It is C++ with two additions:

- **A few extra keywords** for code that runs on the GPU, such as `__global__` and `threadIdx`.
- **A library of functions** starting with `hip`, which the CPU calls to control the GPU, such as `hipMalloc`.

It is AMD's near-copy of NVIDIA's CUDA. Most CUDA tutorials apply if you read `cuda` as `hip`.

A `.hip` file is a C++ source file containing both CPU and GPU code. The `hipcc` compiler builds both parts into one ordinary `.exe`.

#### How a GPU program runs

The CPU and GPU have separate memory, so every program follows the same steps:

1. Allocate memory on the GPU.
2. Copy the input from the CPU to the GPU.
3. Launch a **kernel**, a function that thousands of GPU threads run at once.
4. Wait for the GPU to finish.
5. Copy the result back.
6. Free the GPU memory.

Threads are organised in groups:

| Term | Meaning |
|---|---|
| Thread | One run of the kernel function, usually handling one element |
| Wavefront ("warp") | 32 threads that execute together on this card |
| Block | A group of threads you choose the size of, up to 1024, which can share fast memory |
| Grid | All the blocks in one launch |

#### Syntax you need

| Code | Meaning |
|---|---|
| `#include <hip/hip_runtime.h>` | Makes HIP available |
| `__global__ void f(...)` | `f` is a kernel: it runs on the GPU and is launched by the CPU |
| `threadIdx.x` | This thread's number within its block |
| `blockIdx.x` | This block's number within the grid |
| `blockDim.x` | Threads per block |
| `f<<<blocks, threads>>>(args)` | Launch `f` with that many blocks and threads per block |
| `hipMalloc`, `hipFree` | Allocate and free GPU memory |
| `hipMemcpy(to, from, bytes, direction)` | Copy between CPU and GPU |
| `hipDeviceSynchronize()` | Wait until the GPU has finished |

Every thread runs the same code, so each one must work out which element is its own. This line does that, and you will use it constantly:

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
```

With 256 threads per block, thread 5 of block 2 handles element 2 × 256 + 5 = 517.

#### Worked example: square every number

Create a `learn` folder in the project, and save this as `learn\square.hip`. Type it out rather than pasting it.

```cpp
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

void check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::printf("%s failed: %s\n", what, hipGetErrorString(err));
        std::exit(1);
    }
}

// Runs on the GPU, once per thread.
__global__ void square(const int* in, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i] * in[i];
    }
}

// Runs on the CPU.
int main() {
    hipDeviceProp_t props;
    check(hipGetDeviceProperties(&props, 0), "get device properties");
    std::printf("%s (%s), warpSize %d\n", props.name, props.gcnArchName, props.warpSize);

    const int n = 1000;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;  // rounds up

    std::vector<int> host_in(n), host_out(n);
    for (int i = 0; i < n; ++i) host_in[i] = i;

    int* dev_in = nullptr;
    int* dev_out = nullptr;
    const size_t bytes = n * sizeof(int);
    check(hipMalloc(&dev_in, bytes), "allocate input");
    check(hipMalloc(&dev_out, bytes), "allocate output");
    check(hipMemcpy(dev_in, host_in.data(), bytes, hipMemcpyHostToDevice), "copy to GPU");

    square<<<blocks, threads>>>(dev_in, dev_out, n);
    check(hipGetLastError(), "launch kernel");
    check(hipDeviceSynchronize(), "wait for GPU");

    check(hipMemcpy(host_out.data(), dev_out, bytes, hipMemcpyDeviceToHost), "copy from GPU");

    int wrong = 0;
    for (int i = 0; i < n; ++i) {
        if (host_out[i] != i * i) ++wrong;
    }
    std::printf("%d wrong out of %d\n", wrong, n);

    check(hipFree(dev_in), "free input");
    check(hipFree(dev_out), "free output");
    return wrong == 0 ? 0 : 1;
}
```

Build and run it from the project folder:

```powershell
$env:HIP_VISIBLE_DEVICES = '1'
hipcc --offload-arch=gfx1100 -std=c++20 -O3 learn\square.hip -o learn\square.exe
.\learn\square.exe
```

Expected output on this machine:

```text
AMD Radeon RX 7900 XTX (gfx1100), warpSize 32
0 wrong out of 1000
```

VS Code may not recognise `.hip` files. Click the language name at the bottom right and choose C++.

#### Your task: vector add

Write `learn\vector_add.hip` yourself. It should compute `c[i] = a[i] + b[i]` for two arrays of 1000 `float` values.

1. Start with the kernel. It needs two inputs, one output and the length.
2. Allocate three GPU arrays instead of two.
3. Fill `a` and `b` with small whole numbers, so that the expected answers are exact.
4. Launch it, copy `c` back and check every element.

#### Experiments

Predict the result of each before running it:

1. The launch creates 4 × 256 = 1024 threads for 1000 elements. What are the other 24 doing, and what does `if (i < n)` protect against?
2. Launch one block too few. How many answers are wrong, and which ones?
3. Set `HIP_VISIBLE_DEVICES` to `'0'` and run again. The launch fails with "device kernel image is invalid". Compare `--offload-arch` with the architecture printed. Set it back to `'1'` afterwards.

**Done when:** `vector_add` reports 0 wrong on gfx1100, and you can explain what each line of your kernel does.

### Stage 2: Python package

**Learn:** how Python loads compiled code, and what CMake does.

- Write `pyproject.toml`, `CMakeLists.txt` and a minimal `bindings.cpp` that exposes only `device_info()`.
- Then copy your vector add kernel from `learn/` into `csrc/kernels/vector_add.hip`. Only the kernel moves: Python replaces `main()`.

**Done when:** `pip install -e .` succeeds, and Python can call `device_info()` and vector add.

**Watch for:** this is the least proven part of the plan. Getting `device_info()` working first separates build problems from kernel problems.

### Stage 3: Reduction

**Learn:** wavefronts, shared memory, synchronisation, and combining results across threads.

- Sum an array in two steps: one partial sum per block, then a sum of the partials.
- Use `warpSize` rather than a fixed number.
- Write tests in `tests/`.

**Done when:** the sum is right for 1, 32, 48, 64, 256 and 1024 blocks, and for array lengths 1, 1000 and 1,000,003.

**Think about:** `__shfl_down` only reaches threads in the same wavefront. If the final step uses 64 threads, how many wavefronts is that, and who adds them together?

### Stage 4: Timing harness

**Learn:** why GPU timing is easy to get wrong.

- Add warm-up, repeated timing and statistics.
- Pass real operation and byte counts for each kernel.
- Sweep array sizes from 1 MB to at least 256 MB per array.

| Kernel | Operations | Bytes moved |
|---|---|---|
| Vector add | `n` | `12n` |
| Reduction | `n - 1` | `4n` |

**Done when:** repeat runs agree closely, and the bandwidth chart shows a drop as arrays outgrow the caches.

**Think about:** what would the result look like if you forgot to wait for the GPU before stopping the timer?

### Stage 5: Ceilings and roofline

**Learn:** the difference between being limited by memory and by compute.

- Bandwidth ceiling: the best result from large read, copy and add kernels.
- Compute ceiling: a long chain of multiply-adds held in registers, for FP32 and FP16 separately.
- Plot operations per byte against GFLOPS, on log scales.
- Capture one kernel in Radeon GPU Profiler and explain what it shows.

**Done when:** no kernel sits above its ceiling, and you can say what limits each one.

**This completes the core project.**

### Stage 6: Matrix multiply (extension)

**Learn:** memory access patterns, tiling and matrix instructions.

- Build four versions in order: naive, tiled, register-blocked, then rocWMMA.
- Compare with rocBLAS at the same precision. Report FP32 and FP16 separately.

**Done when:** every version matches rocBLAS within a stated tolerance, and you can explain each speed-up.

### Stage 7: Attention and WebGPU (extensions)

Write a one-page design for each before coding: the question it answers, the baseline and the test.

## 6. Risks

| Risk | Response |
|---|---|
| The Windows build of `hip::device` with pybind11 is untested | Prove it with `device_info()` alone in Stage 2 |
| The integrated GPU is used by accident | Print the device name on every run, and stop if it is not gfx1100 |
| Radeon GPU Profiler may not capture a kernel launched from Python | Profile the standalone Stage 1 program instead |
| Desktop activity disturbs timings | Close GPU-heavy applications, or run the display from the integrated GPU |
| Scope grows before the core is finished | Do not start Stage 6 until Stage 5 is done |

## 7. Progress

- [ ] Stage 0: Environment
- [ ] Stage 1: One kernel, no Python
- [ ] Stage 2: Python package
- [ ] Stage 3: Reduction
- [ ] Stage 4: Timing harness
- [ ] Stage 5: Ceilings and roofline
- [ ] Stage 6: Matrix multiply (extension)
- [ ] Stage 7: Attention and WebGPU (extensions)
