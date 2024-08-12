import gc

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from stgem import logging, merge_dictionary
from stgem.generator import ZeroLevelGenerator
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.rng import RandomNumberGenerator
from stgem.sampler import GeneratorSampler
from stgem.search import SearchSpace
from stgem.sut import SystemUnderTest

# TODO: Currently when TestHeuristic.run is called a second time, there are
# side effects from the previous run. How do we handle this? Do we want to be
# able to call the run several times without side effects?

class TestHeuristic():
    """Abstract base class for test heuristics. Defines the basic interface and
    common functionality for running test heuristics with a limit on resources
    or test executions.
    
    Parameters:
        limit (Limit): The limit object defining the resource or execution limits.
    """
    
    default_parameters = {}

    def __init__(self,
                 sut: SystemUnderTest,
                 limit: Limit,
                 parameters: dict = None):
        self.parameters = parameters if parameters is not None else {}
        self.parameters = merge_dictionary(self.parameters, self.default_parameters)
        self.sut = sut
        self.limit = limit
        
        self.rng = None
        self.search_space = None

        self.min_objective = 1
        
        self.setup_done = False

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__.get(name)
        elif "parameters" in self.__dict__ and name in self.parameters:
            return self.parameters.get(name)
        else:
            raise AttributeError(name)

    def setup(self, seed: int = None, rng: RandomNumberGenerator = None):
        if self.setup_done: return
        
        # Setup the random number generator. Either use the provided RNG or
        # create a new one using the given seed (if seed is None, then a random
        # seed will be used).
        if seed is not None and rng is not None:
            raise ValueError("Specify either a random seed or a random number generator.")
        
        if rng is None:
            rng = RandomNumberGenerator(seed=seed)
        
        self.rng = rng
        
        # Setup the search space.
        self.search_space = SearchSpace(input_vector=self.sut.new_ifv(), rng=self.rng)

        # Start the limit tracking (in case of wall time etc.).
        self.limit.start()
        
        self.setup_done = True

    def step(self) -> dict:
        """
        Abstract method to perform a single step of the heuristic.
        
        Returns:
            dict: The result of the step.
        
        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """
        raise NotImplementedError("TestHeuristic step not implemented.")

    def finalize_step(self, data: pd.DataFrame, step_result: dict):
        pass

    def finalize_run(self, data: pd.DataFrame):
        pass

    def _append_data(self, data: pd.DataFrame, step_result: dict):
        """Appends the results of a step to the collected data.
        
        Parameters:
        data (pd.DataFrame): The dataframe containing all collected data.
        step_result (dict): The results of the current step.
        
        Returns:
        pd.DataFrame: Updated dataframe with the new step results.
        """

        i = data.shape[0] + 1
        new_data = pd.DataFrame(columns=["idx"] + list(step_result.keys()))
        new_data.loc[i, "idx"] = i
        # convert columns containing numpy arrays to object
        for k, v in step_result.items():
            if not np.isscalar(v):
                new_data[k].astype(object)
        for k in step_result:
            new_data.loc[i, k] = step_result[k]
        data = pd.concat([data, new_data])
        return data

    def run(self, seed=None, quiet=False):
        """
        Run the test heuristic by calling the method step repeatedly until
        the stopping condition defined by a Limit object is satisfied.
        
        Args:
            quiet (bool, optional): If True, suppresses logging output. Defaults to False.
        
        Returns:
            pd.DataFrame: Collected data as a dataframe.
        """

        data = pd.DataFrame()

        # The setup method might have been called before to set up the RNG
        # etc. according to user preferences. If not, then we setup with the
        # given seed here. Previous setup takes precedence.
        self.setup(seed=seed)
        
        def get_bar_text(limit, step_result):
            if step_result is None or "objective" not in step_result:
                return str(self.limit)
            else:
                if "estimated_objective" in step_result:
                    return str(self.limit) + " O:{:.3f} ({:.3f})".format(step_result["objective"], step_result["estimated_objective"])
                else:
                    return str(self.limit) + " O:{:.3f}".format(step_result["objective"])

        # This loops forever if the step method does not ensure that the
        # stopping condition is eventually satisfied.
        logging_display = logging.info_bar(manual=True) if not quiet else lambda x: None
        step_result = None
        with logging_display as bar:
            while not self.limit.finished():
                step_result = self.step()
                # TODO: Is this the right place?
                self.limit.add("generated_tests")
                data = self._append_data(data, step_result)
                self.finalize_step(data, step_result)
                bar.text(get_bar_text(self.limit, step_result))
                bar(1 - self.limit.remaining())
            bar.text(get_bar_text(self.limit, step_result))
            bar(1)
        self.finalize_run(data)
        data = data.infer_objects()
        return data

    @classmethod
    def run_n_replicas(cls, n_replicas: int, seed_factory=None, done=None, n_workers=1):
        """
        Runs multiple replicas of the test heuristic in parallel.
        
        Parameters:
        n_replicas (int): Number of replicas to run.
        seed_factory (callable, optional): A callable that generates seeds for the replicas. Default is None.
        done (list, optional): A list of completed replicas. Default is None.
        n_workers (int, optional): Number of parallel workers. Default is 1 (no multiprocessing).
        
        Returns:
        tuple: A tuple containing the results dataframe and the list of completed replicas.
        
        Raises:
            SystemExit: If the number of workers is less than 1.
        """

        if seed_factory is None:
            seed_iterator = iter(range(n_replicas))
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
    """
    Implements a test heuristic for offline test generation using a specified generator.
    
    Parameters:
        sut (SystemUnderTest): The system under test.
        generator (ZeroLevelGenerator): The generator used for test generation.
        ss (SearchSpace, optional): The search space. Defaults to None.
    """

    def __init__(self,
                 sut: SystemUnderTest,
                 generator: ZeroLevelGenerator,
                 limit: Limit):
        """
        Initializes the OfflineTestGeneration with a system under test, generator, and limit.
        
        Args:
            sut (SystemUnderTest): The system under test.
            generator (ZeroLevelGenerator): The generator used for test generation.
            limit (Limit): The limit object to define resource or execution limits.
        """

        super().__init__(sut, limit)
        self.search_space = None
        self.generator = generator

    def setup(self, seed: int = None, rng: RandomNumberGenerator = None):
        if self.setup_done: return
        super().setup(seed=seed, rng=rng)

        self.generator.setup(search_space=self.search_space)

        self.limit.start()

    def step(self):
        """
        Performs a single step of offline test generation.
        
        Returns:
            dict: The generated input feature vector as a dictionary.
        """
        # This assumes that the user has set a limit to test generation.
        # Otherwise an infinite loop might be encountered.
        input_fv, _, _ = self.generator.generate_next(remaining=self.limit.remaining())
        return input_fv.to_dict()


class ExploreExploitOneGoal(TestHeuristic):
    """
    Implements a test heuristic that explores and exploits to achieve a single goal.
    
    Parameters:
        sut (SystemUnderTest): The system under test.
        explore_generator (ZeroLevelGenerator): The generator used for exploration.
        exploit_generator (ZeroLevelGenerator): The generator used for exploitation.
        goal (Monitor): The monitor defining the goal.
        resources_for_exploration (float): Proportion of resources allocated for exploration.
        resources_for_training (float): Proportion of resources allocated for training.
        objective_threshold (float): Threshold for objective to be considered critical.
        min_objective (float): Minimum objective observed.
    """
    def __init__(self,
                 sut: SystemUnderTest,
                 explore_generator: ZeroLevelGenerator,
                 exploit_generator: ZeroLevelGenerator,
                 goal: Monitor,
                 limit: Limit,
                 resources_for_exploration: float = 0.2,
                 resources_for_training: float = 0.8,
                 objective_threshold: float = 0.0):
        """
        Initializes the ExploreExploitOneGoal with system under test, generators, goal, and limits.
        
        Args:
            sut (SystemUnderTest): The system under test.
            explore_generator (ZeroLevelGenerator): The generator used for exploration.
            exploit_generator (ZeroLevelGenerator): The generator used for exploitation.
            goal (Monitor): The monitor defining the goal.
            limit (Limit): The limit object to define resource or execution limits.
            resources_for_exploration (float, optional): Proportion of resources allocated for exploration. Defaults to 0.2.
            resources_for_training (float, optional): Proportion of resources allocated for training. Defaults to 0.8.
            objective_threshold (float, optional): Threshold for objective to be considered critical. Defaults to 0.0.
        """
        super().__init__(sut=sut, limit=limit)

        self.explore_generator = explore_generator
        self.exploit_generator = exploit_generator
        self.sampler = None

        self.goal = goal

        self.resources_for_exploration = resources_for_exploration
        self.resources_for_training = resources_for_training

        self.min_objective = 1.0
        self.objective_threshold = objective_threshold

    def __str__(self):
        return self.__class__.__name__ + "(" + str(self.explore_generator) + "," + str(self.exploit_generator) + ")"

    def setup(self, seed: int = None, rng: RandomNumberGenerator = None):
        """
        Sets up the search space and generators for exploration and exploitation.
        
        Args:
            seed (int, optional): Seed for random number generation. Defaults to None.
        """
        
        if self.setup_done: return
        super().setup(seed=seed, rng=rng)

        # Set up the generators.
        self.explore_generator.setup(search_space=self.search_space)
        if self.exploit_generator:
            self.exploit_generator.setup(search_space=self.search_space)
        # Set up the samplers.
        self.sampler = GeneratorSampler()
        self.sampler.setup(search_space=self.search_space)

        # Start the limit tracking (in case of wall time etc.).
        self.limit.start()
    
    def select_generator(self):
        """Selects an appropriate generator based on the used resources.

        Returns:
            ZeroLevelGenerator: The selected generator.
        """
        
        resources_remaining = self.limit.resources_remaining()
        use_explore_generator = resources_remaining > 1 - self.resources_for_exploration

        if use_explore_generator:
            return self.explore_generator, self.sampler
        else:
            return self.exploit_generator, self.sampler
    
    def train_generator(self, generator):
        """Trains the given generator if training resources allow it."""

        resources_remaining = self.limit.resources_remaining()
        train_generator = resources_remaining > 1 - self.resources_for_training
        if train_generator:
            training_performance = generator.train_on_search_space(remaining=resources_remaining)
        else:
            training_performance = {}

        return training_performance

    def step(self):
        """
        Performs a single step of the explore-exploit heuristic.
        
        Returns:
            dict: The result of the step, including generator used, objective, input and output feature vectors.
        """

        # Select the generator to be trained and which is to be used to
        # generate a test with.
        generator, sampler = self.select_generator()
        
        # Train the generator.
        training_performance = self.train_generator(generator)
        if "training_time" in training_performance:
            self.limit.add("training_time", training_performance["training_time"])

        # Generate a test.
        resources_remaining = self.limit.remaining()
        input_fv, objective_estimate, generation_performance = sampler(generator, limit=self.limit)
        if "generation_time" in generation_performance:
            self.limit.add("generation_time", generation_performance["generation_time"])
        
        # Execute a test.
        output_fv, output_features = self.sut.execute_test_fv(input_fv)
        self.limit.add("executed_tests")
        if "execution_time" in output_features:
            self.limit.add("execution_time", output_features["execution_time"])

        # Find objective for the system trace.
        objective = self.goal(input_fv | output_fv)
        if objective <= self.objective_threshold:
            self.limit.add("critical_test_count")
        self.min_objective = min(objective, self.min_objective)

        self.search_space.record(input_fv, objective)

        r = {
            "generator": generator.__class__.__name__,
            "objective": objective,
            "estimated_objective": objective_estimate
        }
        r = r | input_fv.to_dict() | output_fv.to_dict()
        return r


class ProbabilisticExploreExploitOneGoal(ExploreExploitOneGoal):
    """
    Extends ExploreExploitOneGoal by introducing a probabilistic selection mechanism for the generator.    
    """

    def select_and_train_generator(self):
        """
        Selects and trains the appropriate generator based on a probabilistic mechanism.
        
        Returns:
            ZeroLevelGenerator: The selected generator (explore or exploit).
        """
        if self.search_space.rng.rand() < self.min_objective + 0.05:
            generator = self.explore_generator
        else:
            generator = self.exploit_generator
            generator.train_on_search_space(remaining=self.limit.resources_remaining())

        return generator
