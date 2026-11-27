"""
AXIS-9X: Adaptive VRAM-aware microbatch inference engine
RS-250 controller + front-door monitoring + recovery + true-commit verification
"""

import torch
import gc
import time
import csv
import json
import hashlib
from datetime import datetime, timezone
from typing import Optional

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SimulatedVRAM:
    def __init__(self, total_gb: float = 8.0):
        self.total = int(total_gb * 1024**3)
        self.allocated = 0
        self.reserved = 0
        self.peak = 0

    def allocate(self, num_bytes: int):
        self.allocated += num_bytes
        self.reserved = max(self.reserved, self.allocated)
        self.peak = max(self.peak, self.allocated)

    def free(self, num_bytes: Optional[int] = None):
        if num_bytes is None:
            self.allocated = 0
        else:
            self.allocated = max(0, self.allocated - num_bytes)

    def pressure(self) -> float:
        return self.allocated / self.total if self.total else 0.0

    def report(self) -> dict:
        return {
            "allocated_mb": round(self.allocated / 1024**2, 2),
            "reserved_mb": round(self.reserved / 1024**2, 2),
            "peak_allocated_mb": round(self.peak / 1024**2, 2),
            "free_mb": round((self.total - self.allocated) / 1024**2, 2),
            "pressure": round(self.pressure(), 4),
        }

SIM_VRAM = SimulatedVRAM(total_gb=8.0) if DEVICE.type != "cuda" else None

def get_vram_pressure() -> float:
    if DEVICE.type == "cuda":
        allocated = torch.cuda.memory_allocated(DEVICE)
        total = torch.cuda.get_device_properties(DEVICE).total_memory
        return allocated / total
    return SIM_VRAM.pressure() if SIM_VRAM else 0.0

def memory_report() -> dict:
    if DEVICE.type == "cuda":
        return {
            "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 2),
            "reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
            "free_mb": round(torch.cuda.mem_get_info()[0] / 1024**2, 2),
        }
    return SIM_VRAM.report() if SIM_VRAM else {}

class RS250Controller:
    SAFE = 0.35
    WATCH = 0.40
    THROTTLE = 0.48
    HARD_HOLD = 0.55

    def __init__(self, initial_batch: int = 8, max_batch: int = 16):
        self.batch_size = initial_batch
        self.max_batch = max_batch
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

        if self.cooldown > 0:
            self.cooldown -= 1

        if level == "HARD_HOLD":
            self.state = "STOP"
            self.batch_size = 0
            self.hold_cycles = 5
            self.cooldown = 6
        elif level == "THROTTLE":
            self.state = "DRAIN"
            self.batch_size = max(2, self.batch_size // 2)
            self.hold_cycles = 3
            self.cooldown = 4
        elif level == "WATCH":
            self.state = "RECOVER"
            if self.batch_size > 2:
                self.batch_size = max(2, self.batch_size - 1)
            self.hold_cycles = 2
        else:  # SAFE
            if self.hold_cycles > 0:
                self.hold_cycles -= 1
                self.state = "RECOVER"
            elif self.cooldown == 0:
                self.state = "RESUME"
                if self.batch_size < self.max_batch:
                    self.batch_size += 1

        if (level == "WATCH" and self.cooldown == 0 and
            self.hold_cycles == 0 and
            self.batch_size < self.max_batch and
            len(self.history) % 4 == 0):
            self.batch_size = min(self.max_batch, self.batch_size + 1)
            self.state = "PROBE"

        self.batch_size = max(0, min(self.batch_size, self.max_batch))

        record = {
            "pressure": round(pressure, 5),
            "classification": level,
            "state": self.state,
            "batch_size": self.batch_size,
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
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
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
    def __init__(self, controller: RS250Controller, monitor: FrontDoorMonitor):
        self.controller = controller
        self.monitor = monitor
        self.recovery = RecoveryEngine()
        self.execution_log = []

    def _estimate_bytes(self, tensor: torch.Tensor) -> int:
        return tensor.numel() * tensor.element_size()

    def execute(self, model: torch.nn.Module, inputs: torch.Tensor):
        model.eval()
        total_samples = len(inputs)
        position = 0
        outputs = []

        while position < total_samples:
            decision = self.monitor.inspect()
            batch = decision["batch_size"]

            if batch == 0:
                self.recovery.drain()
                self.controller.hold_cycles = max(0, self.controller.hold_cycles - 1)
                if self.controller.hold_cycles == 0:
                    self.controller.state = "RECOVER"
                    self.controller.batch_size = 1
                continue

            end = min(position + batch, total_samples)
            microbatch = inputs[position:end]

            start_time = time.perf_counter()
            try:
                with torch.inference_mode():
                    if SIM_VRAM:
                        input_bytes = self._estimate_bytes(microbatch)
                        activation_bytes = input_bytes * 10
                        SIM_VRAM.allocate(input_bytes + activation_bytes)

                    gpu_input = microbatch.to(DEVICE, non_blocking=True)
                    output = model(gpu_input)
                    output = move_to_cpu(output)

                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()

                elapsed = time.perf_counter() - start_time
                outputs.append(output)
                position = end

                if SIM_VRAM:
                    SIM_VRAM.free(int(SIM_VRAM.allocated * 0.55))

                record = {
                    "start": position - len(microbatch),
                    "end": position,
                    "batch": len(microbatch),
                    "latency_seconds": round(elapsed, 5),
                    "pressure": round(get_vram_pressure(), 5),
                    "status": "COMMITTED",
                }
                self.execution_log.append(record)

            except torch.cuda.OutOfMemoryError:
                if DEVICE.type != "cuda":
                    raise
                self.recovery.drain()
                self.controller.batch_size = max(1, self.controller.batch_size // 2)
                self.controller.hold_cycles = 2
                self.controller.state = "RECOVER"
                if self.controller.batch_size == 0:
                    raise RuntimeError("AXIS-9X cannot recover GPU allocation.")

        return outputs

class TrueCommit:
    @staticmethod
    def verify(outputs, expected_samples: int) -> dict:
        completed = sum(len(out) if hasattr(out, "__len__") else 0 for out in outputs)
        valid = completed == expected_samples and completed > 0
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
    def __init__(self, initial_batch: int = 8, max_batch: int = 16):
        self.controller = RS250Controller(initial_batch, max_batch)
        self.monitor = FrontDoorMonitor(self.controller)
        self.engine = MicrobatchEngine(self.controller, self.monitor)
        self.audit = ImmutableAudit()
        self.commit = TrueCommit()

    def run(self, model: torch.nn.Module, inputs: torch.Tensor):
        print("\nAXIS-9X EXECUTION STARTED")
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("Inputs must be a PyTorch tensor.")
        if len(inputs) == 0:
            raise ValueError("Input workload is empty.")

        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        initial_memory = memory_report()
        start = time.perf_counter()
        outputs = self.engine.execute(model, inputs)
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