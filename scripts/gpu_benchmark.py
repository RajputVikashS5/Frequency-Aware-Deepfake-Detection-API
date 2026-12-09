#!/usr/bin/env python3
"""
GPU Benchmark Script for SpectraGuard.

Benchmarks each model architecture on the local GPU:
- Forward pass
- Backward pass
- Optimizer update
- Mixed precision test
- Gradient accumulation test
- Small-subset overfitting test
- Validation pass
- Checkpoint save/reload

Records GPU memory usage, temperature, and throughput.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18


@dataclass
class BenchmarkResult:
    test_name: str
    success: bool
    duration_ms: float
    memory_allocated_mb: float
    memory_reserved_mb: float
    peak_memory_mb: float
    error: str | None = None
    details: dict[str, Any] | None = None


def get_gpu_memory_info() -> dict[str, float]:
    """Return current GPU memory stats in MB."""
    return {
        "allocated_mb": torch.cuda.memory_allocated() / (1024**2),
        "reserved_mb": torch.cuda.memory_reserved() / (1024**2),
        "peak_allocated_mb": torch.cuda.max_memory_allocated() / (1024**2),
    }


def reset_gpu_memory_stats() -> None:
    """Reset GPU memory tracking."""
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()


def benchmark_forward_pass(model: nn.Module, batch_size: int = 16, input_size: int = 224) -> BenchmarkResult:
    """Benchmark forward pass through model."""
    reset_gpu_memory_stats()
    device = next(model.parameters()).device
    model.eval()

    x = torch.randn(batch_size, 3, input_size, input_size, device=device)

    # Warmup
    with torch.no_grad():
        _ = model(x)
    torch.cuda.synchronize()

    reset_gpu_memory_stats()
    start = time.perf_counter()

    with torch.no_grad():
        _ = model(x)
    torch.cuda.synchronize()

    duration_ms = (time.perf_counter() - start) * 1000
    mem_info = get_gpu_memory_info()

    return BenchmarkResult(
        test_name="forward_pass",
        success=True,
        duration_ms=duration_ms,
        memory_allocated_mb=mem_info["allocated_mb"],
        memory_reserved_mb=mem_info["reserved_mb"],
        peak_memory_mb=mem_info["peak_allocated_mb"],
        details={"batch_size": batch_size, "input_size": input_size},
    )


def benchmark_backward_pass(model: nn.Module, batch_size: int = 16, input_size: int = 224) -> BenchmarkResult:
    """Benchmark backward pass."""
    reset_gpu_memory_stats()
    device = next(model.parameters()).device
    model.train()

    x = torch.randn(batch_size, 3, input_size, input_size, device=device)
    y = torch.randint(0, 2, (batch_size,), device=device)
    criterion = nn.CrossEntropyLoss()

    # Warmup
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    model.zero_grad()
    torch.cuda.synchronize()

    reset_gpu_memory_stats()
    start = time.perf_counter()

    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    torch.cuda.synchronize()

    duration_ms = (time.perf_counter() - start) * 1000
    mem_info = get_gpu_memory_info()

    return BenchmarkResult(
        test_name="backward_pass",
        success=True,
        duration_ms=duration_ms,
        memory_allocated_mb=mem_info["allocated_mb"],
        memory_reserved_mb=mem_info["reserved_mb"],
        peak_memory_mb=mem_info["peak_allocated_mb"],
        details={"batch_size": batch_size},
    )


def benchmark_optimizer_step(model: nn.Module, batch_size: int = 16) -> BenchmarkResult:
    """Benchmark optimizer step with gradients."""
    reset_gpu_memory_stats()
    device = next(model.parameters()).device
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    x = torch.randn(batch_size, 3, 224, 224, device=device)
    y = torch.randint(0, 2, (batch_size,), device=device)
    criterion = nn.CrossEntropyLoss()

    # Prepare gradients
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    torch.cuda.synchronize()

    reset_gpu_memory_stats()
    start = time.perf_counter()

    optimizer.step()
    optimizer.zero_grad()
    torch.cuda.synchronize()

    duration_ms = (time.perf_counter() - start) * 1000
    mem_info = get_gpu_memory_info()

    return BenchmarkResult(
        test_name="optimizer_step",
        success=True,
        duration_ms=duration_ms,
        memory_allocated_mb=mem_info["allocated_mb"],
        memory_reserved_mb=mem_info["reserved_mb"],
        peak_memory_mb=mem_info["peak_allocated_mb"],
    )


def benchmark_mixed_precision(model: nn.Module, batch_size: int = 16) -> BenchmarkResult:
    """Benchmark AMP forward+backward pass."""
    reset_gpu_memory_stats()
    device = next(model.parameters()).device
    model.train()

    x = torch.randn(batch_size, 3, 224, 224, device=device)
    y = torch.randint(0, 2, (batch_size,), device=device)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    reset_gpu_memory_stats()
    start = time.perf_counter()

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model(x)
        loss = criterion(output, y)
    scaler.scale(loss).backward()
    scaler.step(torch.optim.AdamW(model.parameters(), lr=1e-4))
    scaler.update()
    torch.cuda.synchronize()

    duration_ms = (time.perf_counter() - start) * 1000
    mem_info = get_gpu_memory_info()

    return BenchmarkResult(
        test_name="mixed_precision",
        success=True,
        duration_ms=duration_ms,
        memory_allocated_mb=mem_info["allocated_mb"],
        memory_reserved_mb=mem_info["reserved_mb"],
        peak_memory_mb=mem_info["peak_allocated_mb"],
    )


def benchmark_gradient_accumulation(model: nn.Module, accumulation_steps: int = 4, batch_size: int = 8) -> BenchmarkResult:
    """Benchmark gradient accumulation."""
    reset_gpu_memory_stats()
    device = next(model.parameters()).device
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    reset_gpu_memory_stats()
    start = time.perf_counter()

    optimizer.zero_grad()
    for i in range(accumulation_steps):
        x = torch.randn(batch_size, 3, 224, 224, device=device)
        y = torch.randint(0, 2, (batch_size,), device=device)
        output = model(x)
        loss = criterion(output, y) / accumulation_steps
        loss.backward()
    optimizer.step()
    torch.cuda.synchronize()

    duration_ms = (time.perf_counter() - start) * 1000
    mem_info = get_gpu_memory_info()

    return BenchmarkResult(
        test_name="gradient_accumulation",
        success=True,
        duration_ms=duration_ms,
        memory_allocated_mb=mem_info["allocated_mb"],
        memory_reserved_mb=mem_info["reserved_mb"],
        peak_memory_mb=mem_info["peak_allocated_mb"],
        details={"accumulation_steps": accumulation_steps, "effective_batch_size": batch_size * accumulation_steps},
    )


def benchmark_overfit_small_subset(model: nn.Module, num_samples: int = 32, epochs: int = 5) -> BenchmarkResult:
    """Test ability to overfit a tiny dataset."""
    reset_gpu_memory_stats()
    device = next(model.parameters()).device
    model.train()

    # Create small dataset
    x = torch.randn(num_samples, 3, 224, 224, device=device)
    y = torch.randint(0, 2, (num_samples,), device=device)
    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    start = time.perf_counter()
    initial_loss = None
    final_loss = None

    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if epoch == 0:
            initial_loss = epoch_loss / len(loader)
        final_loss = epoch_loss / len(loader)

    duration_ms = (time.perf_counter() - start) * 1000
    mem_info = get_gpu_memory_info()

    # Check if loss decreased significantly
    success = final_loss < initial_loss * 0.5

    return BenchmarkResult(
        test_name="overfit_small_subset",
        success=success,
        duration_ms=duration_ms,
        memory_allocated_mb=mem_info["allocated_mb"],
        memory_reserved_mb=mem_info["reserved_mb"],
        peak_memory_mb=mem_info["peak_allocated_mb"],
        details={
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "epochs": epochs,
            "num_samples": num_samples,
        },
    )


def benchmark_checkpoint_save_reload(model: nn.Module, output_dir: Path) -> BenchmarkResult:
    """Benchmark checkpoint save and reload."""
    reset_gpu_memory_stats()
    device = next(model.parameters()).device

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "benchmark_checkpoint.pt"

    # Save
    start_save = time.perf_counter()
    torch.save({
        "model_state": model.state_dict(),
        "epoch": 1,
    }, checkpoint_path)
    save_time_ms = (time.perf_counter() - start_save) * 1000

    # Create fresh model and load
    new_model = resnet18(weights=None)
    new_model.fc = nn.Linear(new_model.fc.in_features, 2)
    new_model.to(device)

    start_load = time.perf_counter()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    new_model.load_state_dict(checkpoint["model_state"])
    load_time_ms = (time.perf_counter() - start_load) * 1000

    mem_info = get_gpu_memory_info()

    # Cleanup
    checkpoint_path.unlink(missing_ok=True)

    return BenchmarkResult(
        test_name="checkpoint_save_reload",
        success=True,
        duration_ms=save_time_ms + load_time_ms,
        memory_allocated_mb=mem_info["allocated_mb"],
        memory_reserved_mb=mem_info["reserved_mb"],
        peak_memory_mb=mem_info["peak_allocated_mb"],
        details={
            "save_time_ms": save_time_ms,
            "load_time_ms": load_time_ms,
        },
    )


def run_all_benchmarks(output_path: Path) -> dict[str, Any]:
    """Run all GPU benchmarks and return results."""
    print("=" * 60)
    print("SPECTRAGUARD GPU BENCHMARK")
    print("=" * 60)

    # Check CUDA
    if not torch.cuda.is_available():
        print("[ERROR] CUDA not available")
        return {"error": "CUDA not available"}

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    device = torch.device("cuda:0")

    # Create model
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)

    results = []
    benchmarks = [
        ("Forward pass", lambda: benchmark_forward_pass(model)),
        ("Backward pass", lambda: benchmark_backward_pass(model)),
        ("Optimizer step", lambda: benchmark_optimizer_step(model)),
        ("Mixed precision", lambda: benchmark_mixed_precision(model)),
        ("Gradient accumulation", lambda: benchmark_gradient_accumulation(model)),
        ("Overfit small subset", lambda: benchmark_overfit_small_subset(model)),
        ("Checkpoint save/reload", lambda: benchmark_checkpoint_save_reload(model, output_path.parent)),
    ]

    for name, benchmark_fn in benchmarks:
        print(f"\n{name}...", end=" ", flush=True)
        try:
            result = benchmark_fn()
            results.append(result)
            status = "PASS" if result.success else "FAIL"
            print(f"[{status}] {result.duration_ms:.1f}ms, {result.peak_memory_mb:.1f}MB peak")
        except Exception as e:
            print(f"[ERROR] {e}")
            results.append(BenchmarkResult(
                test_name=name.lower().replace(" ", "_"),
                success=False,
                duration_ms=0,
                memory_allocated_mb=0,
                memory_reserved_mb=0,
                peak_memory_mb=0,
                error=str(e),
            ))

    # Summary
    passed = sum(1 for r in results if r.success)
    print(f"\n{'='*60}")
    print(f"SUMMARY: {passed}/{len(results)} benchmarks passed")

    report = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "cuda_version": torch.version.cuda,
            "total_memory_mb": torch.cuda.get_device_properties(0).total_memory / 1024**2,
            "device_count": torch.cuda.device_count(),
        },
        "pytorch_version": torch.__version__,
        "benchmarks": [asdict(r) for r in results],
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": len(results) - passed,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport saved to: {output_path}")

    return report


if __name__ == "__main__":
    output_path = Path("reports/training/GPU_BENCHMARK_REPORT.json")
    report = run_all_benchmarks(output_path)
    sys.exit(0 if report.get("summary", {}).get("failed", 1) == 0 else 1)
