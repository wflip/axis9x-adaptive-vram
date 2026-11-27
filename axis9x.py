"""
AXIS-9X: Adaptive VRAM-aware microbatch inference engine
RS-250 controller + front-door monitoring + recovery + true-commit verification
"""

import csv
import gc
import hashlib
import json
import time
from datetime import datetime, timezone
from typing import Optional

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SimulatedVRAM:
    """Tracks deterministic byte allocations for CPU/simulated runs."""

    def __init__(self, total_gb: float = 8.0):
        self.total = int(total_gb * 1024**3)
        self.allocated = 0
        self.reserved = 0
        self.peak = 0

    def allocate(self, num_bytes: int, reserved_headroom: int = 0) -> None:
        num_bytes = max(0, int(num_bytes))
        reserved_headroom = max(0, int(reserved_headroom))
        self.allocated += num_bytes
        self.reserved = max(self.reserved, self.allocated + reserved_headroom)
        self.peak = max(self.peak, self.allocated)

    def free(self, num_bytes: Optional[int] = None) -> None:
        if num_bytes is None:
            self.allocated = 0
            self.reserved = 0
        else:
            self.allocated = max(0, self.allocated - int(num_bytes))
            self.reserved = max(self.allocated, self.reserved - int(num_bytes))

    def pressure(self) -> float:
        if self.total <= 0:
            return 0.0
        # Blend active allocations with cached/reserved memory so fragmentation is visible
        effective = self.allocated + 0.25 * max(0, self.reserved - self.allocated)
        return min(1.0, effective / self.total)

    def report(self) -> dict:
        return {
            "allocated_mb": round(self.allocated / 1024**2, 2),
            "reserved_mb": round(self.reserved / 1024**2, 2),
            "peak_allocated_mb": round(self.peak / 1024**2, 2),
            "free_mb": round(max(0, self.total - self.reserved) / 1024**2, 2),
            "pressure": round(self.pressure(), 4),
        }


SIM_VRAM = SimulatedVRAM(total_gb=8.0) if DEVICE.type != "cuda" else None


def get_vram_pressure(reserved_weight: float = 0.25) -> float:
    """
    Computes VRAM pressure in [0.0, 1.0].
    On CUDA, combines active allocated bytes with a fraction of cached/reserved
    bytes to reflect allocator fragmentation alongside hard capacity.
    """
    if DEVICE.type == "cuda":
        props = torch.cuda.get_device_properties(DEVICE)
        total = props.total_memory
        if total <= 0:
            return 0.0
        allocated = torch.cuda.memory_allocated(DEVICE)
        reserved = torch.cuda.memory_reserved(DEVICE)
        cached_only = max(0, reserved - allocated)
        effective = allocated + reserved_weight * cached_only
        return min(1.0, effective / total)
    return SIM_VRAM.pressure() if SIM_VRAM else 0.0


def memory_report() -> dict:
    if DEVICE.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info()
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(DEVICE) / 1024**2, 2),
            "reserved_mb": round(torch.cuda.memory_reserved(DEVICE) / 1024**2, 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated(DEVICE) / 1024**2, 2),
            "free_mb": round(free_bytes / 1024**2, 2),
            "pressure": round(get_vram_pressure(), 4),
        }
    return SIM_VRAM.report() if SIM_VRAM else {}


class RS250Controller:
    SAFE = 0.35
    WATCH = 0.40
    THROTTLE = 0.48
    HARD_HOLD = 0.55

    def __init__(self, initial_batch: int = 8, max_batch: int = 16, min_batch: int = 1):
        if max_batch < 1:
            raise ValueError("max_batch must be at least 1.")
        self.min_batch = max(1, min(min_batch, max_batch))
        self.max_batch = max_batch
        self.batch_size = max(self.min_batch, min(initial_batch, self.max_batch))
        self.state = "RESUME"
        self.hold_cycles = 0
        self.cooldown = 0
        self.history = []

    def classify(self, pressure: float) -> str:
        if pressure >= self.HARD_HOLD:
            return "HARD_HOLD"
        if pressure >= self.THROTTLE:
            return "THROTTLE"
        if pressure >= self.WATCH:
            return "WATCH"
        return "SAFE"

    def update(self, pressure: float) -> dict:
        level = self.classify(pressure)
        self.cooldown = max(0, self.cooldown - 1)

        if level == "HARD_HOLD":
            self.batch_size = 0
            self.state = "STOP"
            self.hold_cycles = 3
            self.cooldown = 4
        elif level == "THROTTLE":
            # Halve active batch while respecting min_batch
            base = self.batch_size if self.batch_size > 0 else self.min_batch
            self.batch_size = max(self.min_batch, base // 2)
            self.state = "DRAIN"
            self.hold_cycles = 2
            self.cooldown = 3
        elif level == "WATCH":
            if self.hold_cycles > 0:
                self.hold_cycles -= 1
                self.state = "RECOVER"
            elif self.batch_size > max(2, self.min_batch):
                self.batch_size -= 1
                self.state = "RECOVER"
                self.hold_cycles = 1
            elif (
                self.cooldown == 0
                and 0 < self.batch_size < self.max_batch
                and len(self.history) % 4 == 0
            ):
                self.batch_size = min(self.max_batch, self.batch_size + 1)
                self.state = "PROBE"
                self.cooldown = 2
            else:
                self.state = "RECOVER"
        else:  # SAFE
            if self.hold_cycles > 0:
                self.hold_cycles -= 1
                self.state = "RECOVER"
            elif self.cooldown == 0 and self.batch_size < self.max_batch:
                if self.batch_size == 0:
                    self.batch_size = self.min_batch
                else:
                    self.batch_size = min(self.max_batch, self.batch_size + 1)
                self.state = "RESUME"
                self.cooldown = 1
            else:
                self.state = "RESUME"

        record = {
            "pressure": round(pressure, 5),
            "classification": level,
            "state": self.state,
            "batch_size": self.batch_size,
            "hold_cycles": self.hold_cycles,
            "cooldown": self.cooldown,
        }
        self.history.append(record)
        return record


class FrontDoorMonitor:
    def __init__(self, controller: RS250Controller):
        self.controller = controller
        self.events = []

    def inspect(self) -> dict:
        pressure = get_vram_pressure()
        decision = self.controller.update(pressure)
        event = {"timestamp": time.time(), **decision}
        self.events.append(event)
        return event


class RecoveryEngine:
    @staticmethod
    def drain() -> float:
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(DEVICE)
        else:
            if SIM_VRAM:
                SIM_VRAM.free()
            gc.collect()
        return get_vram_pressure()

    @staticmethod
    def recover() -> float:
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        else:
            if SIM_VRAM:
                SIM_VRAM.free(int(SIM_VRAM.allocated * 0.5))
        return get_vram_pressure()


def move_to_cpu(output):
    if torch.is_tensor(output):
        return output.detach().cpu()
    if isinstance(output, (tuple, list)):
        return type(output)(move_to_cpu(x) for x in output)
    if isinstance(output, dict):
        return {k: move_to_cpu(v) for k, v in output.items()}
    return output


class MicrobatchEngine:
    def __init__(
        self,
        controller: RS250Controller,
        monitor: FrontDoorMonitor,
        max_consecutive_holds: int = 8,
    ):
        self.controller = controller
        self.monitor = monitor
        self.recovery = RecoveryEngine()
        self.max_consecutive_holds = max_consecutive_holds
        self.execution_log = []

    def _estimate_bytes(self, tensor: torch.Tensor) -> int:
        return tensor.numel() * tensor.element_size()

    def execute(self, model: torch.nn.Module, inputs: torch.Tensor):
        model.eval()
        total_samples = len(inputs)
        position = 0
        consecutive_holds = 0
        outputs = []

        while position < total_samples:
            decision = self.monitor.inspect()
            batch = decision["batch_size"]

            if batch <= 0:
                consecutive_holds += 1
                self.recovery.drain()
                if consecutive_holds >= self.max_consecutive_holds:
                    raise RuntimeError(
                        f"AXIS-9X aborted: VRAM remained in HARD_HOLD after "
                        f"{consecutive_holds} drain cycles (pressure={decision['pressure']})."
                    )
                continue

            consecutive_holds = 0
            end = min(position + batch, total_samples)
            actual_batch = end - position
            microbatch = inputs[position:end]
            allocated_sim_bytes = 0

            start_time = time.perf_counter()
            try:
                with torch.inference_mode():
                    if SIM_VRAM:
                        input_bytes = self._estimate_bytes(microbatch)
                        activation_bytes = input_bytes * 10
                        allocated_sim_bytes = input_bytes + activation_bytes
                        SIM_VRAM.allocate(
                            allocated_sim_bytes,
                            reserved_headroom=input_bytes * 2,
                        )

                    non_blocking = DEVICE.type == "cuda" and microbatch.is_pinned()
                    gpu_input = microbatch.to(DEVICE, non_blocking=non_blocking)
                    output = model(gpu_input)
                    cpu_output = move_to_cpu(output)
                    del gpu_input, output

                elapsed = time.perf_counter() - start_time
                outputs.append((actual_batch, cpu_output))
                position = end

                if SIM_VRAM and allocated_sim_bytes > 0:
                    # Free only this microbatch's active footprint so concurrent pressure stays accurate
                    SIM_VRAM.free(allocated_sim_bytes)

                record = {
                    "start": position - actual_batch,
                    "end": position,
                    "batch": actual_batch,
                    "latency_seconds": round(elapsed, 5),
                    "pressure": round(get_vram_pressure(), 5),
                    "status": "COMMITTED",
                }
                self.execution_log.append(record)

            except torch.cuda.OutOfMemoryError:
                if DEVICE.type != "cuda":
                    raise
                if SIM_VRAM and allocated_sim_bytes > 0:
                    SIM_VRAM.free(allocated_sim_bytes)
                self.recovery.drain()
                current = self.controller.batch_size if self.controller.batch_size > 0 else 1
                self.controller.batch_size = max(self.controller.min_batch, current // 2)
                self.controller.hold_cycles = 2
                self.controller.cooldown = 3
                self.controller.state = "RECOVER"

        return [item for _, item in outputs]


class TrueCommit:
    @staticmethod
    def verify(outputs, expected_samples: int) -> dict:
        completed = 0
        for out in outputs:
            if torch.is_tensor(out):
                completed += out.shape[0] if out.ndim > 0 else 1
            elif hasattr(out, "__len__"):
                completed += len(out)

        valid = completed == expected_samples and expected_samples > 0
        return {
            "expected": expected_samples,
            "completed": completed,
            "verified": valid,
            "commit_status": "TRUE_COMMIT" if valid else "REJECT",
        }


class ImmutableAudit:
    def __init__(self):
        self.records = []

    def record(self, data: dict) -> dict:
        payload = json.dumps(data, sort_keys=True, default=str)
        fingerprint = hashlib.sha256(payload.encode()).hexdigest()
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "fingerprint": fingerprint,
            "record": data,
        }
        self.records.append(entry)
        return entry

    def save(self, filename: str = "axis9x_audit.json"):
        with open(filename, "w") as f:
            json.dump(self.records, f, indent=2)
        print("Audit saved:", filename)


class AXIS9X:
    def __init__(
        self,
        initial_batch: int = 8,
        max_batch: int = 16,
        min_batch: int = 1,
        max_consecutive_holds: int = 8,
    ):
        self.controller = RS250Controller(initial_batch, max_batch, min_batch=min_batch)
        self.monitor = FrontDoorMonitor(self.controller)
        self.engine = MicrobatchEngine(
            self.controller,
            self.monitor,
            max_consecutive_holds=max_consecutive_holds,
        )
        self.audit = ImmutableAudit()
        self.commit = TrueCommit()

    def run(self, model: torch.nn.Module, inputs: torch.Tensor):
        print("\nAXIS-9X EXECUTION STARTED")
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("Inputs must be a PyTorch tensor.")
        if len(inputs) == 0:
            raise ValueError("Input workload is empty.")

        model = model.to(DEVICE)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)

        initial_memory = memory_report()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        start = time.perf_counter()
        outputs = self.engine.execute(model, inputs)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        elapsed = time.perf_counter() - start

        verification = self.commit.verify(outputs, len(inputs))
        final_memory = memory_report()

        report = {
            "system": "AXIS-9X",
            "controller": "RS-250",
            "device": str(DEVICE),
            "samples_requested": len(inputs),
            "execution_seconds": round(elapsed, 4),
            "samples_per_second": round(len(inputs) / max(elapsed, 1e-9), 2),
            "initial_memory": initial_memory,
            "final_memory": final_memory,
            "verification": verification,
            "execution_windows": len(self.engine.execution_log),
            "controller_history": self.controller.history[-8:],
        }

        self.audit.record(report)
        print("\nAXIS-9X EXECUTION REPORT")
        print(json.dumps(report, indent=2, default=str))

        if not verification["verified"]:
            raise RuntimeError("TRUE COMMIT FAILED: output verification rejected.")

        print("\nTRUE COMMIT VERIFIED")
        return outputs, report

    def save_results(self, prefix: str = "axis9x"):
        self.audit.save(f"{prefix}_audit.json")
        with open(f"{prefix}_telemetry.csv", "w", newline="") as f:
            records = self.engine.execution_log
            if records:
                writer = csv.DictWriter(f, fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(records)
        print(f"Telemetry saved: {prefix}_telemetry.csv")


if __name__ == "__main__":
    from torchvision.models import resnet50

    print("AXIS-9X INITIALIZED")
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        print(f"VRAM: {props.total_memory / 1024**3:.2f} GB")

    model = resnet50(weights=None).to(DEVICE)
    test_inputs = torch.randn(64, 3, 224, 224)

    axis = AXIS9X(initial_batch=8, max_batch=16)
    outputs, report = axis.run(model, test_inputs)
    axis.save_results()
