import gc
import os
import json

import numpy as np
import pandas as pd

from io import TextIOWrapper
from joblib import Parallel, delayed

from stgem import logging
from stgem.generator import ZeroLevelGenerator
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.search import SearchSpace
from stgem.sut import SystemUnderTest


# TODO: Currently when TestHeuristic.run is called a second time, there are
# side effects from the previous run. How do we handle this? Do we want to be
# able to call the run several times without side effects?

class TestHeuristic():
    """
    Abstract base class for test heuristics. Defines the basic interface and common functionality
    for running test heuristics with a limit on resources or test executions.

    Parameters:
        limit (Limit): The limit object defining the resource or execution limits.
    """

    def __init__(self, limit: Limit):
        self.limit = limit
        self.file: TextIOWrapper = None

    def setup(self, seed=None):
        pass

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
        """
        Appends the results of a step to the collected data.

        Parameters:
        data (pd.DataFrame): The dataframe containing all collected data.
        step_result (dict): The results of the current step.

        Returns:
        pd.DataFrame: Updated dataframe with the new step results.
        """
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

    def run(self, quiet=False, seed = None):
        """
        Run the test heuristic by calling the method step repeatedly until
        the stopping condition defined by a Limit object is satisfied.

        Args:
            quiet (bool, optional): If True, suppresses logging output. Defaults to False.
            seed  (bool, optiomal): Random seed for the run.

        Returns:
            pd.DataFrame: Collected data as a dataframe.
        """

        # Check if partial results exist
        if os.path.isfile('.partial'):
            return self.resume_from_file()

        data = pd.DataFrame()
        self.setup(seed)

        # This loops forever if the step method does not ensure that the
        # stopping condition is eventually satisfied.
        logging_display = logging.info_bar(manual=True) if not quiet else lambda x: None
        with logging_display as bar:
            while True:
                step_result = self.step()
                self.limit.add("generated_tests")
                data = self._append_data(data, step_result)
                self.finalize_step(data, step_result)
                bar(1 - self.limit.remaining())
                if self.limit.finished():
                    break
                # We can either save the intermediate data here,
                # or we could wrap this in a try-catch statement and only save when it errors
                # This current way is "safer" but at the cost of some performance overhead
                self._checkpoint(step_result)
            bar(1)

        self._remove_partial()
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

    def _remove_partial(self):
        # We could also have functionality to just move the partial file to a results
        # folder if we wanted to keep results as a file
        self.file.close()
        os.remove('.partial')

    def _checkpoint(self, data: pd.DataFrame):
        self.save_to_file('.partial', data)

    def save_to_file(self,
                     filename: str,
                     data: dict | pd.DataFrame
                     ):
        """Saves dataframe to file as a csv.

        Args:
            filename (str): Name of file to write
            data (pd.DataFrame): The data to be written.
        """

        if isinstance(data, dict):
            header, content = self._dict_to_csv(data)
        elif isinstance(data, pd.DataFrame):
            header, content = self._df_to_csv(data)
        else:
            raise Exception('Unknown data type')

        print(f'Saving to file {filename}')

        # Open a new file if one isn't already open
        if not self.file:
            self.file = open(filename, 'w+')
            first = self.file.readline()
            # Prepend the header to content if this is a fresh file
            if first != header:
                content = f'{header}\n{content}'

        self.file.write(content)
        self.file.flush()

        # TODO Save also the current seed
    def _df_to_csv(self, data: pd.DataFrame):

        # Pandas to_csv is a lossy function when the dataframe
        # contains structures like numpy arrays
        # content = data.to_csv(filename, index=False)

        header = ','.join(data.columns.tolist())
        content = ''
        for i in data.index:
            data_row = data.loc[i]

            row = []
            for entry in data_row:
                # Numpy arrays have to be converted to lists as otherwise they
                # get truncated in the middle when converted to a string and we lose data
                if isinstance(entry, np.ndarray):
                    entry = entry.tolist()

                # Values and timestamps arrays
                if isinstance(entry, list) and len(entry) == 2:
                    if isinstance(entry[0], np.ndarray):
                        entry[0] = entry[0].tolist()
                    if isinstance(entry[1], np.ndarray):
                        entry[1] = entry[1].tolist()

                # Wrap arrays in quotes so pandas can take care of parsing them
                row.append(f'"{str(entry)}"' if isinstance(entry, list) else str(entry))

            content += ','.join(row) + '\n'

        return header, content

    def _dict_to_csv(self, data: dict):
        row = []
        header = ','.join(data.keys())
        content = ''
        for i in data:
            entry = data[i]
            # Numpy arrays have to be converted to lists as otherwise they
            # get truncated in the middle when converted to a string and we lose data
            if isinstance(entry, np.ndarray):
                entry = entry.tolist()

            # Values and timestamps arrays
            if isinstance(entry, list) and len(entry) == 2:
                if isinstance(entry[0], np.ndarray):
                    entry[0] = entry[0].tolist()
                if isinstance(entry[1], np.ndarray):
                    entry[1] = entry[1].tolist()

            # Wrap arrays in quotes so pandas can take care of parsing them
            row.append(f'"{str(entry)}"' if isinstance(entry, list) else str(entry))

        content += ','.join(row) + '\n'
        return header, content

    def resume_from_file(self):
        """Resumes the test from a partial file.
        """
        seed = # TODO Retrieve the current seed from a file 
        filename = '.partial'
        raw = pd.read_csv(filename, index_col=False)
        print(f'Resuming from partial file with {raw.shape[0]} entries')

        # Clean dataframe, as the data arrays in the csv are strings
        data = pd.DataFrame()

        self.setup(seed)
        entries = len(raw.index)

        # Train the generator up to the point where the process stopped last
        for i in range(entries):
            row = raw.loc[i]
            # Simulate generating tests so we maintain the limits
            self.limit.add('generated_tests')
            result = self._train(row)
            data = self._append_data(data, result)

        print(f'Continuing execution')
        # Resume execution
        # NOTE: Unsure if this should be here or just call the run function,
        # though that would require modifying it so the existing data can be passed to it
        # Would also need to ensure that the setup doesn't reset the limits
        while not self.limit.finished():
            step_result = self.step()
            self.limit.add('generated_tests')
            data = self._append_data(data, step_result)
            self.finalize_step(data, step_result)
            self._checkpoint(data)

        self._remove_partial()
        self.finalize_run(data)
        data = data.infer_objects()
        return data

    def _train(data: pd.DataFrame):
        raise NotImplementedError

class OfflineTestGeneration(TestHeuristic):
    """
    Implements a test heuristic for offline test generation using a specified generator.

    Parameters:
        sut (SystemUnderTest): The system under test.
        generator (ZeroLevelGenerator): The generator used for test generation.
        ss (SearchSpace, optional): The search space. Defaults to None.
    """

    def __init__(self, sut: SystemUnderTest, generator: ZeroLevelGenerator, limit: Limit):
        super().__init__(limit)
        """
        Initializes the OfflineTestGeneration with a system under test, generator, and limit.

        Args:
            sut (SystemUnderTest): The system under test.
            generator (ZeroLevelGenerator): The generator used for test generation.
            limit (Limit): The limit object to define resource or execution limits.
        """
        self.ss = None
        self.sut = sut
        self.generator = generator

    def setup(self, seed=None):
        """
        Sets up the search space and generator for the offline test generation.

        Args:
            seed (int, optional): Seed for random number generation. Defaults to None.
        """
        self.ss = SearchSpace(input_vector=self.sut.new_ifv(), seed=seed)
        self.generator.setup(search_space=self.ss)
        self.limit.start()

    def step(self):
        """
        Performs a single step of offline test generation.

        Returns:
            dict: The generated input feature vector as a dictionary.
        """
        # This assumes that the user has set a limit to test generation.
        # Otherwise an infinite loop might be encountered.
        input_fv, _ = self.generator.generate_next(remaining=self.limit.remaining())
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
        fitness_threshold (float): Threshold for fitness to be considered critical.
        min_fitness (float): Minimum fitness observed.
    """
    def __init__(self,
                 sut: SystemUnderTest,
                 explore_generator: ZeroLevelGenerator,
                 exploit_generator: ZeroLevelGenerator,
                 goal: Monitor,
                 limit: Limit,
                 resources_for_exploration: float = 0.2,
                 resources_for_training: float = 0.8,
                 fitness_threshold: float = 0.0):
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
            fitness_threshold (float, optional): Threshold for fitness to be considered critical. Defaults to 0.0.
        """
        super().__init__(limit)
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
        """
        Sets up the search space and generators for exploration and exploitation.

        Args:
            seed (int, optional): Seed for random number generation. Defaults to None.
        """
        # Set up the search space.
        self.ss = SearchSpace(input_vector=self.sut.new_ifv(), seed=seed)

        # Set up the generators.
        self.explore_generator.setup(search_space=self.ss)
        if self.exploit_generator:
            self.exploit_generator.setup(search_space=self.ss)

        # Start the limit  tracking (in case of wall time etc.).
        self.limit.start()

    def select_and_train_generator(self):
        """
        Selects and trains the appropriate generator based on the remaining resources.

        Returns:
            ZeroLevelGenerator: The selected generator (explore or exploit).
        """
        resources_remaining = self.limit.resources_remaining()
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
        """
        Performs a single step of the explore-exploit heuristic.

        Returns:
            dict: The result of the step, including generator used, fitness, input and output feature vectors.
        """

        generator = self.select_and_train_generator()

        resources_remaining = self.limit.remaining()

        # This assumes that the user has set a limit to test generation.
        # Otherwise an infinite loop might be encountered.
        input_fv, robustness_estimation = generator.generate_next(remaining=resources_remaining)
        output_fv = self.sut.execute_test_fv(input_fv)
        self.limit.add("executed_tests")

        fitness = self.goal(input_fv | output_fv)
        if fitness <= self.fitness_threshold:
            self.limit.add("critical_test_count")
        self.min_fitness = min(fitness, self.min_fitness)
        self.ss.record(input_fv, fitness)

        r = {'generator': generator.__class__.__name__, 'fitness': fitness} | input_fv.to_dict() | output_fv.to_dict()
        return r

    # Part of the resume from checkpoint routine
    # Trains the generator and maintains the limits for resuming
    def _train(self, row: pd.Series):
        generator = self.select_and_train_generator()
        # We "execute" tests to maintain the limits
        self.limit.add('executed_tests')

        ifv = self.sut.new_ifv()
        inputs = []
        for input in ifv:
            i = row[input.name]
            if isinstance(i, str):
                i = json.loads(i)
            inputs.append(np.array(i))
        ifv.set(inputs)

        ofv = self.sut.new_ofv()
        outputs = []
        for output in ofv:
            o = row[output.name]
            if isinstance(o, str):
                o = json.loads(o)
            outputs.append(np.array(o))
        ofv.set(outputs)

        fitness = row['fitness']
        if fitness <= self.fitness_threshold:
            self.limit.add('critical_test_count')

        self.min_fitness = min(fitness, self.min_fitness)
        self.ss.record(ifv, fitness)
        return {'generator': generator.__class__.__name__, 'fitness': fitness} | ifv.to_dict() | ofv.to_dict()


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
        if self.ss.rng.rand() < self.min_fitness + 0.05:
            generator = self.explore_generator
        else:
            generator = self.exploit_generator
            generator.train_on_search_space(remaining=self.limit.resources_remaining())

        return generator
