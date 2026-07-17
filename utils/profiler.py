import torch
import time
from typing import Callable, Any, Dict
from utils.config import load_config

class Profiler:
    """
    A profiling engine to measure peak memory allocation and prefill latency.
    """
    def __init__(self, warmup_iters: int = None, config_path: str = "config.json"):
        if warmup_iters is None:
            config = load_config(config_path)
            self.warmup_iters = config.get("profiling", {}).get("warmup_iters", 1)
        else:
            self.warmup_iters = warmup_iters
        self.is_warmed_up = False

    def warmup(self, model_forward_fn: Callable, *args, **kwargs):
        """
        Executes warm-up iterations to stabilize GPU clocks before starting any measurement loops.
        """
        if self.is_warmed_up:
            return

        print(f"Running {self.warmup_iters} warm-up iteration(s)...")
        for _ in range(self.warmup_iters):
            with torch.no_grad():
                _ = model_forward_fn(*args, **kwargs)
        
        # Synchronize to ensure warmup is completely finished
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            
        self.is_warmed_up = True
        print("Warm-up complete.")

    def profile_forward(self, model_forward_fn: Callable, *args, **kwargs) -> Dict[str, Any]:
        """
        Intercepts the forward pass to measure exact hardware utilization.
        
        Args:
            model_forward_fn: A callable (like model.generate or model.forward)
            
        Returns:
            A dictionary containing the peak memory in GB, prefill latency in ms, and the output.
        """
        if not self.is_warmed_up:
            self.warmup(model_forward_fn, *args, **kwargs)

        # 1. Peak Memory Allocation Prep
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            
        # 2. Prefill Latency Prep
        # Synchronize before starting the timer to get accurate measurements
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        # Execute the forward pass
        with torch.no_grad():
            output = model_forward_fn(*args, **kwargs)

        # Synchronize after to make sure generation is completely done
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            
        end_time = time.perf_counter()

        # Calculate metrics
        latency_ms = (end_time - start_time) * 1000.0
        
        peak_mem_gb = 0.0
        if torch.cuda.is_available():
            # max_memory_allocated returns bytes
            peak_mem_bytes = torch.cuda.max_memory_allocated()
            peak_mem_gb = peak_mem_bytes / (1024 ** 3)

        return {
            "peak_memory_gb": peak_mem_gb,
            "prefill_latency_ms": latency_ms,
            "output": output
        }
