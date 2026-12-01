import torch


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
    # device = torch.accelerator.current_accelerator(check_available=True) or torch.device("cpu")
