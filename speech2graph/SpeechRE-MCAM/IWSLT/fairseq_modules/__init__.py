import torch.utils.data as tud
from .debug_pickle import walk, try_pickle

_orig_init = tud.DataLoader.__init__
def _patched_init(self, dataset, *args, **kwargs):
    if kwargs.get("num_workers", 0) > 0:
        print("=== PICKLE DEBUG ===", flush=True)
        walk(dataset, "dataset")
        walk(kwargs.get("collate_fn"), "collate_fn")
        try_pickle(dataset, "dataset")
        try_pickle(kwargs.get("collate_fn"), "collate_fn")
    _orig_init(self, dataset, *args, **kwargs)
tud.DataLoader.__init__ = _patched_init
from . import models
from . import tasks
