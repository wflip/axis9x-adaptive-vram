# AXIS-9X

**Adaptive VRAM-Aware Microbatch Inference Engine with RS-250 Controller, Front-Door Monitoring, Automatic Recovery, and True-Commit Verification.**

AXIS-9X is a self-contained PyTorch inference runtime that dynamically adjusts micro-batch sizes based on real-time VRAM pressure. It prevents out-of-memory (OOM) errors, accounts for CUDA allocator fragmentation, recovers cleanly under load, and verifies that every requested sample is processed (**True Commit**).

---

## Core Components

| Component | Role |
| :--- | :--- |
| **RS-250 Controller** | Classifies VRAM pressure into `SAFE`, `WATCH`, `THROTTLE`, and `HARD_HOLD` states with hold/cooldown timers, batch reductions, and upward probing so batch sizes recover rather than staying stuck at `1`. |
| **Front-Door Monitor** | Samples effective VRAM pressure before every execution window and feeds the controller. |
| **Microbatch Engine** | Slices input tensors, runs inference under `torch.inference_mode()`, offloads outputs to CPU, and records per-window latency and pressure. |
| **Recovery Engine** | Runs `gc.collect()` and `torch.cuda.empty_cache()` (with CUDA synchronization) on `HARD_HOLD` or `OutOfMemoryError`, bounded by a max-consecutive-hold limit. |
| **True-Commit Verifier** | Confirms that completed output samples match the requested sample count before accepting a run. |
| **Immutable Audit** | Writes a SHA-256-fingerprinted JSON execution record (`axis9x_audit.json`) and window telemetry CSV (`axis9x_telemetry.csv`). |
| **Simulated VRAM Layer** | Tracks byte-level allocations on CPU environments so controller behavior and pressure curves can be tested without a GPU. |

---

## Requirements

* Python 3.8+
* PyTorch (`torch`)
* `torchvision`

---

## Usage

```python
import torch
from torchvision.models import resnet50

Effective VRAM pressure blends active allocations with a 0.25 weight on cached/reserved allocator blocks:

Pressure Classification Controller State Behavior
< 0.35 SAFE RESUME / RECOVER Ramps batch size up by +1 toward max_batch once hold and cooldown timers clear.
0.35 – 0.40 WATCH RECOVER / PROBE Reduces batch size gently or probes upward when eligible.
0.40 – 0.48 THROTTLE DRAIN Halves batch size (max(min_batch, batch // 2)) and sets hold/cooldown timers.
≥ 0.55 HARD_HOLD STOP Sets batch size to 0, triggers recovery drain, and retries up to max_consecutive_holds.

Validation (NVIDIA Tesla T4)
​Developed and validated on an NVIDIA Tesla T4 via Kaggle notebooks, plus simulated VRAM on CPU:
​100% True Commit: Verified full sample counts across ResNet inference runs.
​Dynamic Throttle & Recovery: Transitions under high VRAM pressure and ramps back up when pressure drops.
​Tesla T4 Benchmark (ResNet-152): ~52 samples/s throughput, ~0.28 s average window latency, and controlled peak VRAM usage.
​Outputs
​axis.save_results(prefix="axis9x") writes:
​<prefix>_audit.json — Run report, memory snapshots, controller history, commit verification, and SHA-256 fingerprint.
​<prefix>_telemetry.csv — Per-window sample range, batch size, latency, VRAM pressure, and commit status.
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




