"""One Windows CUDA 12 contention trial with a separate, time-limited SGEMM process."""
import ctypes as ct
import multiprocessing as mp
import os
from pathlib import Path
import time

from aqos import core, devices, vram
from benchmarks import evaluation, pressure, study


def checked(status):
    if status:
        raise RuntimeError(f"CUDA or cuBLAS error {status}")


def workload(stop, ready):
    # Process exit releases the private CUDA context, including on helper failure.
    folder = Path(os.environ["CUDA_PATH"]) / "bin"
    with os.add_dll_directory(str(folder)):
        runtime = ct.WinDLL(str(folder / "cudart64_12.dll"))
        blas = ct.WinDLL(str(folder / "cublas64_12.dll"))
        checked(runtime.cudaSetDevice(0))
        handle = ct.c_void_p()
        checked(blas.cublasCreate_v2(ct.byref(handle)))
        n = 1536
        size = ct.c_size_t(n * n * 4)
        a, b, c = (ct.c_void_p() for _ in range(3))
        for buf in (a, b, c):
            checked(runtime.cudaMalloc(ct.byref(buf), size))
            checked(runtime.cudaMemset(buf, 1, size))
        one, zero = ct.c_float(1), ct.c_float(0)
        deadline = time.monotonic() + 60
        while not stop.is_set() and time.monotonic() < deadline:
            end = time.monotonic() + .025
            while time.monotonic() < end:
                checked(blas.cublasSgemm_v2(handle, 0, 0, n, n, n, ct.byref(one),
                                             a, n, b, n, ct.byref(zero), c, n))
                checked(runtime.cudaDeviceSynchronize())
            ready.set()
            stop.wait(.010)


def run():
    profiles = devices.profiles()
    row, = study.candidates(core.bank(), ["q4"], ["cuda"], profiles)
    case = next(c for c in evaluation.cases() if c["split"] == "train")
    hw = core.hardware()
    reason = pressure.check("baseline", row, hw) or study.reason(
        row, study.analyze_case(case), hw, profiles)
    if reason:
        raise RuntimeError(reason)
    stop, ready = mp.Event(), mp.Event()
    helper = mp.Process(target=workload, args=(stop, ready), daemon=True)
    with vram.Monitor() as monitor:
        if monitor.reason:
            raise RuntimeError(monitor.reason)
        helper.start()
        try:
            if not ready.wait(15):
                raise RuntimeError("GPU helper failed to start")
            time.sleep(1.5)
            result = pressure.probe("gpu", row, case, profiles, monitor)
            result.update(workload="sgemm-1536-25ms-10ms", idle=hw)
            if not helper.is_alive():
                result["error"] = "GPU helper stopped early"
        finally:
            stop.set()
            helper.join(3)
            if helper.is_alive():
                helper.terminate()
                helper.join(2)
        if helper.exitcode != 0:
            result["error"] = "GPU helper failed"
    path = core.LOCAL / "pressure" / str(time.time_ns()) / "trial.jsonl"
    core.log(path, result)
    print(path, flush=True)
    if result.get("error"):
        raise SystemExit(result["error"])


if __name__ == "__main__":
    run()
