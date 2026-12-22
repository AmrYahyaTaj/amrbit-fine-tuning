import torch

print("=" * 50)
print("AMRBIT AI - Hardware Inspection")
print("=" * 50)

print("PyTorch Version:", torch.__version__)
print("CUDA Version:", torch.version.cuda)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)

    print("Total VRAM:", round(properties.total_memory / 1024**3, 2), "GB")

    print("Compute Capability:", torch.cuda.get_device_capability(0))

    print("Supported Architectures:", torch.cuda.get_arch_list())

    print("BF16 Supported:", torch.cuda.is_bf16_supported(including_emulation=False))

    free, total = torch.cuda.mem_get_info()

    print("Free VRAM:", round(free / 1024**3, 2), "GB")

    # Real GPU computation
    x = torch.rand(1024, 1024, device="cuda")

    y = torch.matmul(x, x)

    torch.cuda.synchronize()

    print("Computation Device:", y.device)
    print("GPU Test: SUCCESS")

else:
    print("GPU Test: FAILED")
    print("CUDA is not available.")
