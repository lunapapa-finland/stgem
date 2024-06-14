import gymnasium

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal, SignalRepresentation
from stgem.sut import SystemUnderTest
import gymnasium as gym

import numpy as np


class GYM(SystemUnderTest):
    """Description here
    """

    def __init__(self, env_name: str, env_params: {}, inputs: FeatureVector, outputs: FeatureVector) -> None:
        super().__init__()

        if type(env_name) != str:
            raise Exception("Environment name must be a string.")

        # if not isinstance(inputs, FeatureVector) or not isinstance(outputs, FeatureVector):
        #    raise TypeError('Inputs and outputs must be of type FeatureVector')

        self.env_name = env_name
        if env_params == {}:
            self.env = gym.make(env_name)
        else:
            self.env = gym.make(env_name, render_mode=env_params['render_mode'])

        if not hasattr(self.env, 'reset') or not hasattr(self.env, 'step'):
            raise Exception(f"The environment {env_name} is not a valid Gymnasium environment.")

        self.inputs = inputs
        self.outputs = outputs

    def reset(self):
        return self.env.reset()

    def new_ifv(self) -> FeatureVector:
        return self.inputs

    def new_ofv(self) -> FeatureVector:
        return self.outputs

    def from_ifv_to_testinput(self, input_fv: FeatureVector):
        inputs = []
        for feature in input_fv:
            print(feature)
            inputs.append(feature.synthesize_signal())

        timestamps = inputs[0][0]
        if type(self.env.action_space) == gymnasium.spaces.discrete.Discrete:
            values = [np.round(input[1], 0) for input in inputs]
        else:
            values = [input[1] for input in inputs]

        return (timestamps, values)

    def from_testouput_to_ofv(self, output) -> FeatureVector:
        fv = self.new_ofv()
        timestamps = output[0]
        values = output[1:]

        toSet = []
        for entry in values:
            toSet.append([timestamps, entry])

        fv.set(toSet)
        return fv

    def execute_test(self, test_input):
        results = []
        idx = 0

        timestamps, inputs = test_input
        start_time = timestamps[0]
        stop_time = timestamps[-1]
        step = timestamps[1] - start_time
        time = start_time

        obs, info = self.reset()
        results.append((time, *obs))

        while time < stop_time:
            action = int([i[idx] for i in inputs][0])
            obs, reward, terminated, truncated, info = self.env.step(action)

            time += step
            idx += 1

            results.append((time, *obs))

            if terminated or truncated:
                obs, info = self.reset()

        self.env.close()

        return np.asarray(results).T


def extract_gym_features(env_name: str) -> FeatureVector:
    """Creates feature vectors for the Gymnasium environment based on the action and observation space.

    Args:
        env_name (str): Name of the Gymnasium environment.

    Raises:
        Exception: If the environment doesn't exist

    Returns:
        FeatureVector: input and output feature vectors, in that order.
    """

    env = gym.make(env_name)

    input_features = []
    output_features = []

    """Discrete Action space
    This class represents a finite subset of integers, more specifically a set of the form.
        {a, a+1,...,a+n-1}
    Starts at 0, unless specified otherwise (with start=1).
    """
    if type(env.action_space) == gymnasium.spaces.discrete.Discrete:
        input_features.append(PiecewiseConstantSignal(name=f'action',
                                                      piece_durations=[5] * 5,  # Arbitrary
                                                      min_value=0,
                                                      max_value=env.action_space.n))

    # TODO: add support for more action spaces

    # Output is usually of the type Box
    for i in range(env.observation_space.shape[0]):
        output_features.append(Signal(name=f'observation_{i}',
                                      min_value=env.observation_space.low[i],
                                      max_value=env.observation_space.high[i]))

    # TODO: add support for more observation spaces

    input_fv = FeatureVector(name='inputs', features=input_features)
    output_fv = FeatureVector(name='outputs', features=output_features)

    return input_fv, output_fv
