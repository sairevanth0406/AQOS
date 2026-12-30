"""Optional NVML observation. Device usage and process usage have distinct scopes."""
import time


class Monitor:
    def __init__(self):
        self.api = None
        self.reason = "NVML unavailable"
        self.reset()

    def __enter__(self):
        try:
            import pynvml as nv
        except ImportError:
            return self
        try:
            nv.nvmlInit()
            self.api = nv
            if nv.nvmlDeviceGetCount() != 1:
                self.reason = "Expected a single NVIDIA GPU"
                return self
            self.handle = nv.nvmlDeviceGetHandleByIndex(0)
            self.reason = None
        except nv.NVMLError:
            self.reason = "NVML initialization failed"
        return self

    def __exit__(self,*args):
        if self.api is not None:
            try:
                self.api.nvmlShutdown()
            except self.api.NVMLError:
                pass

    def reset(self):
        self.before = self.peak = self.max_load = None
        self.process_peaks = {}
        self.samples = 0
        self.last = None
        self.max_gap_ms = 0.
        self.read_errors = 0

    def sample(self):
        if self.reason:
            return
        nv = self.api
        now = time.monotonic()
        try:
            mem = nv.nvmlDeviceGetMemoryInfo(self.handle)
        except nv.NVMLError:
            self.read_errors += 1
            return
        if self.last is not None:
            self.max_gap_ms = max(self.max_gap_ms, (now-self.last)*1000)
        self.last = now
        used = mem.used / 2**20
        if self.before is None:
            self.before = used
        self.peak = max(self.peak or 0.,used)
        self.samples += 1
        try:
            load = nv.nvmlDeviceGetUtilizationRates(self.handle).gpu
            self.max_load = max(self.max_load or 0,load)
        except nv.NVMLError:
            pass
        try:
            for process in nv.nvmlDeviceGetComputeRunningProcesses(self.handle):
                size = process.usedGpuMemory
                # WDDM may report None or an unsigned unavailable sentinel.
                if isinstance(size,int) and 0 < size <= mem.total:
                    self.process_peaks[process.pid] = max(
                        self.process_peaks.get(process.pid,0),size/2**20)
        except nv.NVMLError:
            pass

    def report(self,pid):
        return dict(vram_samples=self.samples, vram_read_errors=self.read_errors,
                    gpu_peak_pct=self.max_load, gpu_before_mb=self.before,
                    gpu_peak_used_mb=self.peak,
                    gpu_delta_mb=self.peak-self.before if self.samples else None,
                    worker_vram_peak_mb=self.process_peaks.get(pid),
                    vram_max_gap_ms=self.max_gap_ms if self.samples>=2 else None,
                    vram_warning=self.reason or ("No in-flight GPU samples" if self.samples<2 else None))
