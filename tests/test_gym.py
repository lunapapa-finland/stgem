from stgem.systems.gym import GYM, extract_gym_features
from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.task import generate_critical_tests
from stgem.limit import ExecutionCount

# TODO: Currently render_mode: 'human'|'rgb' will crash with the error pygame.error: display Surface quit
def test_gym():
    env = 'MountainCarContinuous-v0'
    env_params = {'render_mode': 'None', 'continuous': False}
    time_steps = 1000

    inputs, outputs = extract_gym_features(env=env, env_params=env_params, time_steps=time_steps)

    sut = GYM(env=env,
              env_params=env_params,
              inputs=inputs,
              outputs=outputs,
              )

    critical_tests, all_tests, tester = generate_critical_tests(
        sut=sut,
        # observation_0 is the position of the car along the x-axis where >= 0.45 is the goal position
        formula=f'always[0, {str(time_steps)}] (observation_0 <= 0.45)',
        limit=ExecutionCount(5000),
        generator='WOGAN'
    )


if __name__ == '__main__':
    test_gym()
