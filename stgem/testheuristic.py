import gc

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from stgem import logging
from stgem.stop_conditions import StopCondition
from stgem.generator import ZeroLevelGenerator
from stgem.monitor import Monitor
from stgem.search import SearchSpace
from stgem.sut import SystemUnderTest

# TODO: Currently when TestHeuristic.run is called a second time, there are
# side effects from the previous run. How do we handle this? Do we want to be
# able to call the run several times without side effects?

class TestHeuristic():

    def __init__(self, stop_condition: StopCondition):
        self.stop_condition = stop_condition

    def setup(self, seed=None):
        pass

    def step(self) -> dict:
        raise NotImplementedError("TestHeuristic step not implemented.")

    def finalize_step(self, data: pd.DataFrame, step_result: dict):
        pass

    def finalize_run(self, data: pd.DataFrame):
        pass

    def _append_data(self, data: pd.DataFrame, step_result: dict):
        i = data.shape[0] + 1
        new_data = pd.DataFrame(columns=step_result.keys(), index=[i])
        # convert columns containing numpy arrays to object
        for k, v in step_result.items():
            if not np.isscalar(v):
                new_data[k].astype(object)
        for k in step_result.keys():
            new_data.loc[i, k] = step_result[k]
        data = pd.concat([data, new_data])
        return data

    def run(self, quiet=False):
        """Run the test heuristic by calling the method step repeatedly until
        the stopping condition is satisfied. Returns the collected data as a
        data frame."""

        data = pd.DataFrame()
        self.setup()

        # This loops forever if the step method does not ensure that the
        # stopping condition is eventually satisfied.
        logging_display = logging.info_bar(manual=True) if not quiet else lambda x: None
        with logging_display as bar:
            while True:
                step_result = self.step()
                self.stop_condition.add("generated_tests")
                data = self._append_data(data, step_result)
                self.finalize_step(data, step_result)
                bar(1 - self.stop_condition.remaining())
                if self.stop_condition.finished():
                    break
            bar(1)
        self.finalize_run(data)
        data = data.infer_objects()
        return data

    @classmethod
    def run_n_replicas(cls, n_replicas: int, seed_factory=None, done=None, n_workers=1):
        if seed_factory is None:
            seed_iterator = iter(range(1, n_replicas + 1))
            seed_factory = (lambda: next(seed_iterator))
        else:
            seed_factory = seed_factory

        # This is because the CI pipeline gets a segmentation fault for calling
        # garbage collection for some reason.
        garbage_collect = True

        def run_one_replica(idx, done):
            results = pd.DataFrame()
            if done is None:
                done = []

            seed = seed_factory()
            if not idx in done:
                algorithm = cls()
                algorithm.setup(seed=seed)
                result = algorithm.run()

                result.insert(0, "Replica", idx)
                result.insert(1, "Seed", seed)
                results = pd.concat([results, result], ignore_index=True)

                done.append(idx)

            # Delete generator and force garbage collection. This is
            # especially important when using Matleb SUTs as several
            # Matlab instances take quite a lot of memory.
            del algorithm
            if garbage_collect:
                gc.collect()

            return results, done

        if done is None:
            done = []

        if n_workers < 1:
            raise SystemExit("The number of workers must be positive.")
        elif n_workers == 1:
            # Do not use multiprocessing.
            replicas = []
            for idx in range(n_replicas):
                replicas.append(run_one_replica(idx, done))
        else:
            # Use multiprocessing
            indexes = range(n_replicas)
            replicas = Parallel(n_jobs=n_workers)(delayed(run_one_replica)(i, done) for i in indexes)

        results = pd.DataFrame()

        for r in replicas:
            results = pd.concat([results, r[0]], ignore_index=True)
            done.append(r[1])

        return results, done


class OfflineTestGeneration(TestHeuristic):

    def __init__(self, sut: SystemUnderTest, generator: ZeroLevelGenerator, stop_condition: StopCondition):
        super().__init__(stop_condition)
        self.ss = None
        self.sut = sut
        self.generator = generator

    def setup(self, seed=None):
        self.ss = SearchSpace(input_vector=self.sut.new_ifv(), seed=seed)
        self.generator.setup(search_space=self.ss)
        self.stop_condition.start()

    def step(self):
        # This assumes that the user has set a limit to test generation.
        # Otherwise an infinite loop might be encountered.
        input_fv, _ = self.generator.generate_next(remaining=self.stop_condition.remaining())
        self.stop_condition.add("generated_tests")
        return input_fv.to_dict()


class ExploreExploitOneGoal(TestHeuristic):

    def __init__(self,
                 sut: SystemUnderTest,
                 explore_generator: ZeroLevelGenerator,
                 exploit_generator: ZeroLevelGenerator,
                 goal: Monitor,
                 stop_condition: StopCondition,
                 resources_for_exploration: float = 0.2,
                 resources_for_training: float = 0.8,
                 fitness_threshold: float = 0.0):
        super().__init__(stop_condition)
        self.sut = sut

        self.explore_generator = explore_generator
        self.exploit_generator = exploit_generator

        self.goal = goal

        self.resources_for_exploration = resources_for_exploration
        self.resources_for_training = resources_for_training

        self.min_fitness = 1.0
        self.fitness_threshold = fitness_threshold

    def __str__(self):
        return self.__class__.__name__ + "(" + str(self.explore_generator) + "," + str(self.exploit_generator) + ")"

    def setup(self, seed: int = None):
        # Set up the search space.
        self.ss = SearchSpace(input_vector=self.sut.new_ifv(), seed=seed)

        # Set up the generators.
        self.explore_generator.setup(search_space=self.ss)
        if self.exploit_generator:
            self.exploit_generator.setup(search_space=self.ss)

        # Start the stop condition (in case of wall time etc.).
        self.stop_condition.start()

    def select_and_train_generator(self):
        resources_remaining = self.stop_condition.resources_remaining()
        use_explore_generator = resources_remaining > 1 - self.resources_for_exploration
        train_generator = resources_remaining > 1 - self.resources_for_training

        if use_explore_generator:
            generator = self.explore_generator
        else:
            generator = self.exploit_generator
            if train_generator:
                generator.train_on_search_space(remaining=resources_remaining)
        return generator

    def step(self):
        # TODO: Consume times etc.

        generator = self.select_and_train_generator()

        resources_remaining = self.stop_condition.remaining()
        input_fv, robustness_estimation = generator.generate_next(remaining=resources_remaining)
        output_fv = self.sut.execute_test_fv(input_fv)
        self.stop_condition.add("executed_tests")

        fitness = self.goal(input_fv | output_fv)
        if fitness <= self.fitness_threshold:
            self.stop_condition.add("critical_test_count")
        self.min_fitness = min(fitness, self.min_fitness)
        self.ss.record(input_fv, fitness)

        r = {'generator': generator.__class__.__name__, 'fitness': fitness} | input_fv.to_dict() | output_fv.to_dict()
        return r


class ProbabilisticExploreExploitOneGoal(ExploreExploitOneGoal):

    def select_and_train_generator(self):
        if self.ss.rng.rand() < self.min_fitness + 0.05:
            generator = self.explore_generator
        else:
            generator = self.exploit_generator
            generator.train_on_search_space(remaining=self.stop_condition.resources_remaining())

        return generator

