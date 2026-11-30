import torch

print("PyTorch version :", torch.__version__)
print("CUDA available :", torch.cuda.is_available())

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)

    print("GPU name        :", props.name)
    print("Compute capab.  :", f"{major}.{minor}")
    print("GPU memory (GB) :", round(props.total_memory / 1024**3, 1))
    print("Tensor Cores    : probably yes (compute capability 7.0 or higher)")
else:
    print("No CUDA GPU found.")