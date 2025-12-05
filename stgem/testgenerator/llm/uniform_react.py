"""Uniform generator facade for the ReAct refactor."""

from __future__ import annotations

from dataclasses import dataclass, field

from stgem.features import FeatureVector
from stgem.rng import RandomNumberGenerator
from stgem.search import SearchSpace


@dataclass
class UniformG_React:
	"""Uniform exploration tool backed by the SearchSpace sampler."""

	search_space: SearchSpace
	seed: int
	rng: RandomNumberGenerator = field(init=False)

	def __post_init__(self) -> None:
		if self.search_space is None:
			raise RuntimeError("UniformG_React requires a configured search space.")
		self.rng = RandomNumberGenerator(seed=self.seed)
		self.search_space.rng = self.rng

	def generate(self) -> FeatureVector:
		"""Sample a new FeatureVector representing a root candidate."""

		return self.search_space.sample_input_vector()
