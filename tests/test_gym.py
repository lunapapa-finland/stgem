from stgem.systems.gym import GYM, extract_gym_features
from stgem.task import generate_critical_tests
from stgem.limit import ExecutionCount
from stgem.config import set_seed

def test_gym(seed=0):
    env = 'MountainCarContinuous-v0'
    env_params = {'render_mode': 'none', 'continuous': False, 'seed': seed}
    time_steps = 1000

    inputs, outputs = extract_gym_features(env=env, env_params=env_params, time_steps=time_steps)

    sut = GYM(
        env=env,
        env_params=env_params,
        inputs=inputs,
        outputs=outputs,
    )

    # observation_0 is the position of the car along the x-axis where >= 0.45 is the goal position
    critical_tests, all_tests, tester = generate_critical_tests(
        sut=sut,
        formula=f'always[0, {str(time_steps-2)}] (eventually[0, 1] (observation_0 <= 0.45) )',
        limit=ExecutionCount(20),
        generator='OGAN'
    )

    print(critical_tests)


if __name__ == '__main__':
    for replica in range(50):
        set_seed(replica)
        print(f'Seed: {replica}')
        test_gym(replica)
