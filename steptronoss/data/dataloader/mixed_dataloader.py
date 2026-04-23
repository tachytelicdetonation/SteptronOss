from __future__ import annotations

from typing import Literal

from steptronoss.data.datasets.base_language_dataset import Dataset
from steptronoss.data.datasets.compile_dataset import CompiledDataset
from steptronoss.data.nextable import LazyUpdateNextable
from steptronoss.data.samplers.base_sampler import (
    LoopedSequentialSampler,
    LoopedShuffleSampler,
    WeightedRandomSampler,
)


class MixedSampleDataloader(LazyUpdateNextable):
    def __init__(
        self,
        datasets: list[Dataset | CompiledDataset],
        epochs: list[float],
        dataset_sampling: Literal["sequential", "random"] | list[Literal["sequential", "random"]] = "random",
    ):
        if len(datasets) == 0:
            raise ValueError("datasets cannot be empty.")
        if len(datasets) != len(epochs):
            raise ValueError("datasets and epochs must have the same length.")

        self.datasets = datasets
        self.ds_epochs = epochs
        self.dataset_sampling = self._normalize_dataset_sampling(dataset_sampling, len(datasets))

        self._weights: list[float] = []
        self._in_domain_samplers: list[LoopedShuffleSampler | LoopedSequentialSampler] = []
        for idx, (dataset, epoch, sampling_strategy) in enumerate(
            zip(self.datasets, self.ds_epochs, self.dataset_sampling, strict=True)
        ):
            size = len(dataset)
            if size <= 0:
                raise ValueError("Dataset is empty.")
            if float(epoch) <= 0:
                raise ValueError("Epoch must be positive.")

            self._in_domain_samplers.append(self._build_in_domain_sampler(sampling_strategy, size=size, idx=idx))
            self._weights.append(float(epoch) * float(size))

        self._inter_domain_sampler = WeightedRandomSampler(
            size=len(self.datasets),
            base_seed=1234,
            weights=self._weights,
        )
        self._pending_item: tuple[int, int] | None = None
        self.data_idx = 0
        self._length = int(sum(self._weights))

    @staticmethod
    def _normalize_dataset_sampling(
        dataset_sampling: Literal["sequential", "random"] | list[Literal["sequential", "random"]],
        num_datasets: int,
    ) -> list[Literal["sequential", "random"]]:
        if isinstance(dataset_sampling, str):
            normalized = [dataset_sampling] * num_datasets
        else:
            normalized = list(dataset_sampling)
            if len(normalized) != num_datasets:
                raise ValueError("dataset_sampling list must have the same length as datasets.")

        invalid = [strategy for strategy in normalized if strategy not in {"sequential", "random"}]
        if invalid:
            raise ValueError(
                f"dataset_sampling contains unsupported strategy: {invalid[0]!r}. "
                "Supported strategies are 'sequential' and 'random'."
            )
        return normalized

    @staticmethod
    def _build_in_domain_sampler(
        sampling_strategy: Literal["sequential", "random"],
        size: int,
        idx: int,
    ) -> LoopedShuffleSampler | LoopedSequentialSampler:
        if sampling_strategy == "random":
            return LoopedShuffleSampler(size=size, base_seed=1234 + idx)
        return LoopedSequentialSampler(size=size)

    def __len__(self):
        return self._length

    def get(self):
        if self._pending_item is None:
            domain_idx = self._inter_domain_sampler.get()
            sample_idx = self._in_domain_samplers[domain_idx].get()
            self._pending_item = (domain_idx, sample_idx)
        domain_idx, sample_idx = self._pending_item
        return self.datasets[domain_idx][sample_idx]

    def update(self) -> None:
        if self._pending_item is None:
            domain_idx = self._inter_domain_sampler.get()
        else:
            domain_idx, _sample_idx = self._pending_item
        self._inter_domain_sampler.update()
        self._in_domain_samplers[domain_idx].update()
        self._pending_item = None
        self.data_idx += 1

    def state_dict(self):
        return {
            "data_idx": self.data_idx,
            "inter_domain_sampler": self._inter_domain_sampler.state_dict(),
            "in_domain_samplers": [sampler.state_dict() for sampler in self._in_domain_samplers],
        }

    def load_state_dict(self, state_dict):
        self.data_idx = state_dict.get("data_idx", 0)
        inter_state = state_dict.get("inter_domain_sampler")
        if inter_state is not None:
            self._inter_domain_sampler.load_state_dict(inter_state)

        sampler_states = state_dict.get("in_domain_samplers", [])
        for sampler, sampler_state in zip(self._in_domain_samplers, sampler_states, strict=False):
            sampler.load_state_dict(sampler_state)

        self._pending_item = None
