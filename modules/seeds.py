import random

import torch


# call right before the random part it controls, so that part gives the same result
# no matter what ran before it
def set_seed(seed):
    random.seed(seed)
    # the CPU and the GPU
    torch.manual_seed(seed)
