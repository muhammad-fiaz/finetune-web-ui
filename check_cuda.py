import torch

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
