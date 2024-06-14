from stgem.systems.gym import GYM, extract_gym_features
from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.task import generate_critical_tests
from stgem.limit import ExecutionCount


# TODO: check min, max values, piece_duration????, sampling_period (depends on env)
def test_gym():
    env_name = 'LunarLander-v2'
    inputs, outputs = extract_gym_features(env_name)

    sut = GYM(env_name=env_name,
              env_params={'render_mode': 'human'},
              inputs=inputs,
              outputs=outputs,
              )

    _, all, _ = generate_critical_tests(
        sut=sut,
        formula='observation_6 > 1 and observation_7 > 1',
        limit=ExecutionCount(10),
        generator='Random'
    )

    print(all)


if __name__ == '__main__':
    test_gym()
