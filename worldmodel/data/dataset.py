"""PyTorch Dataset for (S_t, a_t, dt, S_{t+1}) pairs."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class TransitionDataset(Dataset):
    """Dataset of state transition tuples."""

    def __init__(
        self,
        states: torch.Tensor,      # (N, C, Z, Y, X)
        actions: torch.Tensor,     # (N, A)
        dts: torch.Tensor,         # (N,)
        next_states: torch.Tensor, # (N, C, Z, Y, X)
    ):
        self.states = states
        self.actions = actions
        self.dts = dts
        self.next_states = next_states

        n = len(self.states)
        if len(self.actions) != n or len(self.dts) != n or len(self.next_states) != n:
            raise ValueError("States, actions, dts, and next_states must have the same length")

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int):
        return (
            self.states[idx],
            self.actions[idx],
            self.dts[idx],
            self.next_states[idx],
        )