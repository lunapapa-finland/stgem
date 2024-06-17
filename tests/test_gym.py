from stgem.systems.gym import GYM, extract_gym_features
from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.task import generate_critical_tests
from stgem.limit import ExecutionCount


# TODO: check min, max values, piece_duration????, sampling_period (depends on env)
def test_gym():
    # env = 'LunarLander-v2'
    # env = 'MountainCar-v0'
    env = 'MountainCarContinuous-v0'
    env_params = {'render_mode': None, 'continuous': True}
    inputs, outputs = extract_gym_features(env=env, env_params=env_params, time_steps=5)

    sut = GYM(env=env,
              env_params=env_params,
              inputs=inputs,
              outputs=outputs,
              )

    _, all, _ = generate_critical_tests(
        sut=sut,
        # formula='observation_6 > 1 and observation_7 > 1',
        formula='observation_0 < 0.5',
        limit=ExecutionCount(5),
        generator='Random'
    )


if __name__ == '__main__':
    test_gym()
