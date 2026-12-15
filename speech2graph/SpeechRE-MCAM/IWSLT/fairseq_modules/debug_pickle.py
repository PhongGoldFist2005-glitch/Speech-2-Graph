import types, pickle
import torch

_SKIP = (str, bytes, int, float, bool, type(None), torch.Tensor)

def walk(obj, path="obj", seen=None, depth=0, maxdepth=14):
    seen = seen if seen is not None else set()
    if isinstance(obj, _SKIP) or id(obj) in seen or depth > maxdepth:
        return
    seen.add(id(obj))

    if isinstance(obj, (types.FunctionType, types.MethodType)):
        f = obj.__func__ if isinstance(obj, types.MethodType) else obj
        if "<locals>" in f.__qualname__ or f.__name__ == "<lambda>":
            print(f"[LOCAL FN] {path}  ->  {f.__module__}.{f.__qualname__}", flush=True)
        if isinstance(obj, types.MethodType):
            walk(obj.__self__, path + ".__self__", seen, depth + 1)
        return

    if isinstance(obj, dict):
        items = list(obj.items())[:50]
        for k, v in items:
            walk(v, f"{path}[{k!r}]", seen, depth + 1)
    elif isinstance(obj, (list, tuple, set)):
        for i, v in enumerate(list(obj)[:5]):   # dataset có 200k mẫu, chỉ cần vài phần tử
            walk(v, f"{path}[{i}]", seen, depth + 1)
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():          # nn.Module: gồm cả _modules, _parameters
            walk(v, f"{path}.{k}", seen, depth + 1)

def try_pickle(obj, name):
    try:
        pickle.dumps(obj)
        print(f"[PICKLE OK] {name}", flush=True)
    except Exception as e:
        print(f"[PICKLE FAIL] {name}: {e}", flush=True)