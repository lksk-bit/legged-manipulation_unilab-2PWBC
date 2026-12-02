"""Fixed-shape CUDA Graph calls with one real warm-up update."""

from __future__ import annotations

import torch


class CudaGraph:
    """Replay a tensor-only operation over stable inputs and owned outputs.

    The first call executes on a warm-up stream. The second records and replays
    the graph. Each call therefore performs exactly one operation, including
    calls whose operation updates an optimizer or consumes random numbers.
    Returned tensors from a replay are reused by the next call.
    """

    def __init__(self, fn, device, *, generators=()):
        self.fn = fn
        self.device = torch.device(device)
        self.generators = tuple(generators)
        self.stream = None
        self.graph = None
        self.replays = 0

    def __call__(self, *inputs):
        current = torch.cuda.current_stream(self.device)
        if self.stream is None:
            self.inputs = tuple(value.detach().clone() for value in inputs)
            self.stream = torch.cuda.Stream(device=self.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                result = self.fn(*self.inputs)
            current.wait_stream(self.stream)
            return result
        for target, value in zip(self.inputs, inputs, strict=True):
            if (value.shape, value.dtype, value.device) != (target.shape, target.dtype, target.device):
                raise ValueError("CUDA Graph input shape, dtype or device changed")
            target.copy_(value)
        if self.graph is None:
            graph = torch.cuda.CUDAGraph()
            for generator in self.generators:
                graph.register_generator_state(generator)
            with torch.cuda.graph(graph, stream=self.stream):
                self.outputs = self.fn(*self.inputs)
            self.graph = graph
        self.graph.replay()
        self.replays += 1
        return self.outputs
