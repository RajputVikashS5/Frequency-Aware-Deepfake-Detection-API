#!/usr/bin/env python3
"""GPU environment discovery script for SpectraGuard."""

import json
import os
import platform
import sys
from datetime import datetime

def check_pytorch_cuda():
    """Check PyTorch and CUDA availability."""
    import torch
    import torchvision

    result = {
        "pytorch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "devices": []
    }

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            result["devices"].append({
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "capability": torch.cuda.get_device_capability(i),
                "total_memory_mb": torch.cuda.get_device_properties(i).total_memory / (1024 * 1024),
                "multiprocessors": torch.cuda.get_device_properties(i).multi_processor_count
            })

    return result


def check_gpu_info():
    """Get GPU information using nvidia-smi."""
    import subprocess

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,temperature.gpu,utilization.gpu,power.draw,power.limit",
             "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10
        )

        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            gpus = []
            for line in lines:
                parts = [p.strip() for p in line.split(',')]
                gpus.append({
                    "name": parts[0] if len(parts) > 0 else "",
                    "total_memory_mb": float(parts[1]) if len(parts) > 1 else 0,
                    "free_memory_mb": float(parts[2]) if len(parts) > 2 else 0,
                    "temperature_c": float(parts[3]) if len(parts) > 3 else 0,
                    "utilization_percent": float(parts[4]) if len(parts) > 4 else 0,
                    "power_draw_w": float(parts[5]) if len(parts) > 5 else 0,
                    "power_limit_w": float(parts[6]) if len(parts) > 6 else 0
                })
            return {"success": True, "gpus": gpus}
        else:
            return {"success": False, "error": result.stderr}
    except Exception as e:
        return {"success": False, "error": str(e)}


def check_system_info():
    """Get system information."""
    import psutil

    return {
        "os": platform.system(),
        "os_version": platform.version(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "ram_total_mb": round(psutil.virtual_memory().total / (1024 * 1024)),
        "ram_available_mb": round(psutil.virtual_memory().available / (1024 * 1024)),
        "cpu_count": os.cpu_count(),
        "disk_info": {
            "total_gb": round(psutil.disk_usage('/').total / (1024**3)),
            "free_gb": round(psutil.disk_usage('/').free / (1024**3))
        }
    }


def test_cuda_operations():
    """Test actual CUDA operations."""
    import torch

    results = {
        "cuda_available": False,
        "tests": {}
    }

    if not torch.cuda.is_available():
        return results

    results["cuda_available"] = True

    try:
        # Test tensor allocation on GPU
        x = torch.randn(1000, 1000).cuda()
        results["tests"]["tensor_allocation"] = {"success": True}
    except Exception as e:
        results["tests"]["tensor_allocation"] = {"success": False, "error": str(e)}

    try:
        # Test matrix multiplication
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        results["tests"]["matrix_multiplication"] = {"success": True}
    except Exception as e:
        results["tests"]["matrix_multiplication"] = {"success": False, "error": str(e)}

    try:
        # Test CUDA synchronization
        torch.cuda.synchronize()
        results["tests"]["cuda_synchronization"] = {"success": True}
    except Exception as e:
        results["tests"]["cuda_synchronization"] = {"success": False, "error": str(e)}

    try:
        # Test forward pass with a small model
        model = torch.nn.Sequential(
            torch.nn.Linear(100, 100),
            torch.nn.ReLU(),
            torch.nn.Linear(100, 10)
        ).cuda()
        input_tensor = torch.randn(32, 100).cuda()
        output = model(input_tensor)
        results["tests"]["forward_pass"] = {"success": True, "output_shape": list(output.shape)}
    except Exception as e:
        results["tests"]["forward_pass"] = {"success": False, "error": str(e)}

    try:
        # Test backward pass
        model = torch.nn.Linear(100, 10).cuda()
        input_tensor = torch.randn(32, 100).cuda()
        output = model(input_tensor)
        loss = output.sum()
        loss.backward()
        results["tests"]["backward_pass"] = {"success": True}
    except Exception as e:
        results["tests"]["backward_pass"] = {"success": False, "error": str(e)}

    try:
        # Test automatic mixed precision
        scaler = torch.cuda.amp.GradScaler()
        with torch.cuda.amp.autocast():
            model = torch.nn.Linear(100, 10).cuda()
            input_tensor = torch.randn(32, 100).cuda()
            output = model(input_tensor)
            loss = output.sum()
        scaled_loss = scaler.scale(loss)
        scaled_loss.backward()
        results["tests"]["mixed_precision"] = {"success": True}
    except Exception as e:
        results["tests"]["mixed_precision"] = {"success": False, "error": str(e)}

    return results


def main():
    """Main entry point."""
    print("=" * 60)
    print("SPECTRAGUARD - LOCAL GPU ENVIRONMENT DISCOVERY")
    print("=" * 60)

    report = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "hostname": platform.node(),
        "system_info": check_system_info(),
        "pytorch_cuda": check_pytorch_cuda(),
        "gpu_info": None,
        "cuda_operations_test": None
    }

    # Check GPU info
    gpu_result = check_gpu_info()
    report["gpu_info"] = gpu_result

    # Test CUDA operations
    cuda_tests = test_cuda_operations()
    report["cuda_operations_test"] = cuda_tests

    # Print summary
    print("\n--- SYSTEM INFO ---")
    sys_info = report["system_info"]
    print(f"OS: {sys_info['os']} {sys_info['os_version']}")
    print(f"Processor: {sys_info['processor']}")
    print(f"Python: {sys_info['python_version']}")
    print(f"RAM: {sys_info['ram_total_mb']} MB total, {sys_info['ram_available_mb']} MB available")
    print(f"CPU Cores: {sys_info['cpu_count']}")
    print(f"Disk: {sys_info['disk_info']['total_gb']} GB total, {sys_info['disk_info']['free_gb']} GB free")

    print("\n--- PYTORCH/CUDA ---")
    pt = report["pytorch_cuda"]
    print(f"PyTorch: {pt['pytorch_version']}")
    print(f"Torchvision: {pt['torchvision_version']}")
    print(f"CUDA Available: {pt['cuda_available']}")
    print(f"CUDA Version: {pt['cuda_version']}")
    print(f"cuDNN Version: {pt['cudnn_version']}")
    print(f"GPU Count: {pt['device_count']}")
    for dev in pt["devices"]:
        print(f"  - {dev['name']} ({dev['total_memory_mb']:.0f} MB)")

    print("\n--- NVIDIA GPU INFO ---")
    if gpu_result["success"]:
        for gpu in gpu_result["gpus"]:
            print(f"  {gpu['name']}")
            print(f"    Memory: {gpu['total_memory_mb']:.0f} MB total, {gpu['free_memory_mb']:.0f} MB free")
            print(f"    Temp: {gpu['temperature_c']}C, Utilization: {gpu['utilization_percent']}%")
            print(f"    Power: {gpu['power_draw_w']:.1f}W / {gpu['power_limit_w']:.1f}W")
    else:
        print(f"Failed to get GPU info: {gpu_result.get('error', 'Unknown error')}")

    print("\n--- CUDA OPERATIONS TEST ---")
    tests = report["cuda_operations_test"]
    for test_name, test_result in tests["tests"].items():
        status = "PASS" if test_result["success"] else "FAIL"
        print(f"  [{status}] {test_name}")
        if "error" in test_result:
            print(f"        Error: {test_result['error']}")

    # Save report
    output_path = r"E:\Projects\Deepfake detector\reports\training\LOCAL_GPU_ENVIRONMENT.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n--- REPORT SAVED ---")
    print(f"Full report saved to: {output_path}")

    # Final verdict
    print("\n--- VERDICT ---")
    if cuda_tests["cuda_available"] and all(t["success"] for t in cuda_tests["tests"].values()):
        print("[PASS] CUDA is available and working correctly.")
        print("Training can proceed on local GPU.")
    else:
        print("[FAIL] CUDA configuration issues detected.")
        print("Review the operation test results for details.")

    print("=" * 60)

    return 0 if cuda_tests["cuda_available"] else 1


if __name__ == "__main__":
    sys.exit(main())
