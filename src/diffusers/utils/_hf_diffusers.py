import importlib
import sys
from typing import Any


def hf_import(module_name: str) -> Any:
    """Import a module from the installed Hugging Face diffusers package."""
    src_paths = [path for path in sys.path if path.endswith("/src") or path.endswith("\\src")]
    removed: list[str] = []
    for path in src_paths:
        if path in sys.path:
            sys.path.remove(path)
            removed.append(path)
    try:
        return importlib.import_module(module_name)
    finally:
        for path in reversed(removed):
            sys.path.insert(0, path)


def hf_getattr(dotted_path: str) -> Any:
    module_name, _, attribute_name = dotted_path.rpartition(".")
    module = hf_import(module_name)
    return getattr(module, attribute_name)
