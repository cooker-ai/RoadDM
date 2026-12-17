"""Generic forward-hook collector for frozen diffusion feature experiments."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import AbstractContextManager

import torch
from torch import Tensor, nn


def _first_tensor(output: object) -> Tensor | None:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(output, dict):
        for item in output.values():
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    return None


class FeatureCollector(AbstractContextManager["FeatureCollector"]):
    """Capture outputs of explicitly named modules without changing the model."""

    def __init__(
        self,
        model: nn.Module,
        module_names: Iterable[str],
        detach: bool = True,
    ) -> None:
        self.model = model
        self.module_names = tuple(module_names)
        self.detach = detach
        self.outputs: dict[str, Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _hook(self, name: str):
        def capture(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> None:
            tensor = _first_tensor(output)
            if tensor is None:
                raise TypeError(f"module {name!r} did not return a tensor-like output")
            self.outputs[name] = tensor.detach() if self.detach else tensor

        return capture

    def __enter__(self) -> "FeatureCollector":
        modules = dict(self.model.named_modules())
        missing = [name for name in self.module_names if name not in modules]
        if missing:
            raise KeyError(f"unknown module names: {missing}")
        self.outputs.clear()
        self._handles = [
            modules[name].register_forward_hook(self._hook(name))
            for name in self.module_names
        ]
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        return None
