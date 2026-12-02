"""Device-resident time-major replay; histories stop at episode boundaries."""

from __future__ import annotations

import torch


class Replay:
    def __init__(self, capacity, envs, device, seed, storage_device=None):
        self.capacity = capacity
        self.device = torch.device(device)
        self.storage_device = torch.device(storage_device or device)
        self.rng = torch.Generator(device=self.storage_device).manual_seed(seed)
        self.cursor = 0
        self.episode = torch.zeros(envs, device=self.storage_device, dtype=torch.long)
        self.data = {}

    def append(self, done, **batch):
        self.append_many(done.unsqueeze(0), **{k: v.unsqueeze(0) for k, v in batch.items()})

    def append_many(self, done, **batch):
        """Write a time chunk with at most two contiguous writes per field."""
        done = done.to(self.storage_device)
        increments = done.long()
        episodes = self.episode + increments.cumsum(dim=0) - increments
        batch.update(episode=episodes, done=done)
        length = len(done)
        keep = min(length, self.capacity)
        offset = (self.cursor + length - keep) % self.capacity
        head = min(keep, self.capacity - offset)
        for k, value in batch.items():
            if k not in self.data:
                self.data[k] = torch.empty(
                    (self.capacity, *value.shape[1:]), device=self.storage_device, dtype=value.dtype
                )
            value = value[-keep:].to(self.storage_device)
            self.data[k][offset : offset + head].copy_(value[:head])
            if head < keep:
                self.data[k][: keep - head].copy_(value[head:])
        self.episode += increments.sum(dim=0)
        self.cursor += length

    def _indices(self, window, count, groups):
        oldest = max(0, self.cursor - self.capacity)
        if self.cursor - oldest < window:
            return None
        device = self.storage_device
        candidates = (groups, count * 8 if window > 1 else count)
        start = torch.randint(
            oldest, self.cursor - window + 1, candidates, generator=self.rng, device=device
        )
        env = torch.randint(len(self.episode), candidates, generator=self.rng, device=device)
        if window > 1:
            episodes = self.data["episode"]
            valid = episodes[start % self.capacity, env] == episodes[(start + window - 1) % self.capacity, env]
            choices = valid.long().argsort(dim=1, descending=True, stable=True)[:, :count]
            available = valid.gather(1, choices).sum(1, keepdim=True)
            # Validate all batches before any optimizer step, with one host read.
            if not available.all().item():
                return None
            choices = choices.gather(1, torch.arange(count, device=device) % available)
            start, env = start.gather(1, choices), env.gather(1, choices)
        return start, env

    def sample_dynamics(self, window, count, updates):
        indices = self._indices(window, count, updates)
        if indices is None:
            return None
        start, env = indices
        offsets = torch.arange(window, device=self.storage_device)
        slots = (start[:, None, :] + offsets[None, :, None]) % self.capacity
        # [update, window, batch, ...]. Each optimizer call gets contiguous
        # views into one gather, including when replay is stored on the CPU.
        keys = ("state", "next_state", "target", "context")
        fields = {
            k: self.data[k][slots, env[:, None, :]].to(self.device)
            for k in keys if k in self.data
        }
        return [{k: v[i] for k, v in fields.items()} for i in range(updates)]

    def sample(self, window, count, history=1, *, policy=None):
        if policy is None:
            policy = window == 1
        if not policy:
            batches = self.sample_dynamics(window, count, 1)
            return batches[0] if batches is not None else None
        indices = self._indices(window, count, 1)
        if indices is None:
            return None
        start, env = (value.squeeze(0) for value in indices)
        device = self.storage_device
        slots = (start + torch.arange(window, device=device)[:, None]) % self.capacity
        keys = ("state", "controller", "context", "elapsed", "command_state")
        result = {k: self.data[k][slots, env].to(self.device) for k in keys if k in self.data}
        oldest = max(0, self.cursor - self.capacity)
        ids = self.data["episode"]
        prefix = start + torch.arange(-history, 0, device=device)[:, None]
        prev_slots = prefix.clamp_min(oldest) % self.capacity
        same = (prefix >= oldest) & (ids[prev_slots, env] == ids[start % self.capacity, env])
        for key in ("leg_frame", "arm_frame"):
            frames = self.data[key][prev_slots, env] * same.unsqueeze(-1)
            result[key] = frames.transpose(0, 1).to(self.device)
        return result
