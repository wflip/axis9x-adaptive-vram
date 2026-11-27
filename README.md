# AXIS-9X

**Adaptive VRAM-Aware Microbatch Inference Engine with RS-250 Controller, Front-Door Monitoring, Automatic Recovery, and True-Commit Verification.**

AXIS-9X is a lightweight, self-contained PyTorch inference runtime that dynamically adjusts micro-batch sizes based on real-time VRAM pressure. It prevents out-of-memory (OOM) crashes, accounts for CUDA allocator fragmentation, recovers cleanly under memory spikes, and cryptographically audits every execution window while guaranteeing 100% sample completion (**True Commit**).

---

## Architecture & Core Components

| Component | Role |
| :--- | :--- |
| **RS-250 Controller** | Classifies VRAM pressure into `SAFE`, `WATCH`, `THROTTLE`, and `HARD_HOLD` regimes. Uses hysteresis (`hold_cycles`), `cooldown` timers, and periodic upward `PROBE` steps to maximize throughput without thrashing or stalling at batch size 1. |
| **Front-Door Monitor** | Samples effective VRAM pressure (active allocations + weighted reserved cache) before every microbatch window and feeds the controller. |
| **Microbatch Engine** | Slices input tensors dynamically, runs inference under `torch.inference_mode()`, offloads outputs to CPU, and logs per-window latency and pressure. |
| **Recovery Engine** | Executes `gc.collect()` and `torch.cuda.empty_cache()` (with explicit CUDA synchronization) on `HARD_HOLD` or caught `OutOfMemoryError` events, bounded by a max-hold circuit breaker. |
| **True-Commit Verifier** | Validates that the exact number of completed output samples matches the input request before accepting the run. |
| **Immutable Audit** | Generates a SHA-256-fingerprinted JSON execution report (`axis9x_audit.json`) and window-level CSV telemetry (`axis9x_telemetry.csv`). |
| **Simulated VRAM Layer** | Deterministic byte-level VRAM simulator allowing full controller and pressure-curve validation on CPU-only environments. |

---

## Installation

### Requirements
* Python 3.8+
* PyTorch (`torch`)
* `torchvision` (optional, for running the built-in ResNet example)

```bash
git clone [https://github.com/your-username/axis-9x.git](https://github.com/your-username/axis-9x.git)
cd axis-9x
pip install torch torchvision


import torch

RS-250 Control Policy
​Effective VRAM pressure blends active allocated memory with a fraction (0.25) of cached/reserved memory to detect allocator fragmentation before a hard OOM occurs:

Pressure Band Classification Controller State Action
< 0.35 SAFE RESUME / RECOVER Ramps batch size up by +1 up to max_batch once hold and cooldown timers clear.
0.35 – 0.40 WATCH RECOVER / PROBE Steps batch size down gently (-1) or probes upward (+1) every 4 windows when stable.
0.40 – 0.48 THROTTLE DRAIN Halves active batch size (max(min_batch, batch // 2)) and sets recovery cooldowns.
≥ 0.55 HARD_HOLD STOP Pauses execution (batch_size = 0), triggers RecoveryEngine.drain(), and retries up to max_consecutive_holds.

from torchvision.models import resnet50
from axis9x import AXIS9X, DEVICE

model = resnet50(weights=None).to(DEVICE)
inputs = torch.randn(64, 3, 224, 224)

axis = AXIS9X(
    initial_batch=8,
    max_batch=16,
    min_batch=1,
    max_consecutive_holds=8,
)

outputs, report = axis.run(model, inputs)
axis.save_results(prefix="axis9x")


