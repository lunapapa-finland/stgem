from discriminator_score_step import ScoreStep
from stgem.algorithm.hyperheuristic.algorithm import HyperHeuristic
from stgem.algorithm.ogan.algorithm import OGAN
from stgem.algorithm.ogan.model import OGAN_Model
from stgem.algorithm.random.algorithm import Random
from stgem.algorithm.random.model import Uniform, LHS
from stgem.selector import WeightSelector
from stgem.selector.mab import MABSelector
from stgem.systems import Matlab_Simulink

from stgem.generator import Search
from stgem.task import generate_critical_tests

mode = "stop_at_first_objective"

ogan_parameters = {"fitness_coef": 0.95,
                   "train_delay": 1,
                   "N_candidate_tests": 1,
                   "reset_each_training": True
                   }

ogan_model_parameters = {
    "convolution": {
        "optimizer": "Adam",
        "discriminator_lr": 0.001,
        "discriminator_betas": [0.9, 0.999],
        "generator_lr": 0.0001,
        "generator_betas": [0.9, 0.999],
        "noise_batch_size": 8192,
        "generator_loss": "MSE,Logit",
        "discriminator_loss": "MSE,Logit",
        "generator_mlm": "GeneratorNetwork",
        "generator_mlm_parameters": {
            "noise_dim": 20,
            "hidden_neurons": [128, 128, 128],
            "hidden_activation": "leaky_relu"
        },
        "discriminator_mlm": "DiscriminatorNetwork1dConv",
        "discriminator_mlm_parameters": {
            "feature_maps": [16, 16],
            "kernel_sizes": [[2, 2], [2, 2]],
            "convolution_activation": "leaky_relu",
            "dense_neurons": 128
        },
        "train_settings_init": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32},
        "train_settings": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32}
    }
}


def get_sut(mode=None):
    sut_parameters = {"type": "simulink",
                      "model_file": "at/Autotrans_shift",
                      "input_type": "piecewise constant signal",
                      "output_type": "signal",
                      "inputs": ["THROTTLE", "BRAKE"],
                      "outputs": ["SPEED", "RPM", "GEAR"],
                      "input_range": [[0, 100], [0, 325]],
                      "output_range": [[0, 125], [0, 4800], [0, 4]],
                      "simulation_time": 30,
                      "time_slices": [5, 5],
                      "sampling_step": 0.01
                      }

    return Matlab_Simulink(sut_parameters)


def build_specification(selected_specification):
    # Some ARCH-COMP specifications have requirements whose horizon is longer
    # than the output signal for some reason. Thus strict horizon check needs
    # to be disabled in some cases.
    #
    # The requirements ATX1* and ATX2 are from "Falsification of hybrid systems
    # using adaptive probabilistic search" by Ernst et al.
    if selected_specification == "AT1":
        specification = "always[0,20](SPEED < 120)"

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification == "AT2":
        specification = "always[0,10](RPM < 4750)"

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification.startswith("AT5"):
        G = int(selected_specification[-1])
        specification = "always[0,30]( ( GEAR != {0} and (eventually[0.001,0.1](GEAR == {0})) ) -> ( eventually[0.001,0.1]( always[0,2.5](GEAR == {0}) ) ) )".format(
            G)

        specifications = [specification]
        strict_horizon_check = False
    elif selected_specification.startswith("AT6"):
        A = selected_specification[-1]

        def getSpecification(A):
            if A == "A":
                UB = 4
                SL = 35
            elif A == "B":
                UB = 8
                SL = 50
            else:
                UB = 20
                SL = 65

            return "always[0,30](RPM < 3000) -> always[0,{0}](SPEED < {1})".format(UB, SL)

        if selected_specification.endswith("ABC"):
            specification = "{} and {} and {}".format(getSpecification("A"), getSpecification("B"),
                                                      getSpecification("C"))

            # specifications = [getSpecification("A"), getSpecification("B"), getSpecification("C")]
            specifications = [specification]
        else:
            specification = getSpecification(A)

            specifications = [specification]

        strict_horizon_check = True
    elif selected_specification.startswith("ATX1"):
        G = int(selected_specification[-1])
        # Only for G == 3 or G == 4.
        specification = "always[0,30]( (GEAR == {0}) -> (SPEED > 10*{0}) )".format(G)

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification == "ATX2":
        specification = "not(always[10,30]( (50 <= SPEED) and (SPEED <= 60) ))"

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification.startswith("ATX6"):
        # This is a variant of AT6 from "Falsification of Hybrid Systems Using
        # Adaptive Probabilistic Search".
        V = int(selected_specification[-1])
        if V == 1:
            V1 = 80
            V2 = 4500
            T = 30
        else:
            V1 = 50
            V2 = 2700
            T = 30

        specification = "always[0,10](SPEED < {}) or eventually[0,{}]({} < RPM)".format(V1, T, V2)

        specifications = [specification]
        strict_horizon_check = True
    else:
        raise Exception("Unknown specification '{}'.".format(selected_specification))

    return specifications, strict_horizon_check


def step_factory(N_objectives=1, setup="default"):
    mode = "stop_at_first_objective"
    # mode = "exhaust_budget"

    # setup = "discriminator_score"
    # setup = "ARCH23"

    if setup == "ARCH23":
        # The rationale here is that the total budget is 1500 executions, and
        # we would like to use 25% (375) of it for random search. However, we
        # want to minimize the number of executions required for a
        # falsification, so we do not want to spend all the initial 375
        # executions for random search and we want to start OGAN earlier. Thus
        # we use 75 initial random executions and then we do a random execution
        # in place of OGAN with probability 0.21. This amounts, on average, to
        # 375 executions during 1500 total executions.
        step_1 = Search(mode=mode,
                        budget_threshold={"executions": 75},
                        algorithm=Random(model=LHS({"samples": 75}))
                        )
        model_parameters = ogan_model_parameters["convolution"]
        if N_objectives > 1:
            # Use MAB selector for multiple objectives.
            algorithms = [OGAN(model=OGAN_Model(model_parameters), parameters=ogan_parameters) for _ in
                          range(N_objectives)]
            algorithm1 = HyperHeuristic(
                algorithms=algorithms,
                training_selector=MABSelector({"warm_up": 30})
            )
        else:
            algorithm1 = OGAN(model=OGAN_Model(model_parameters), parameters=ogan_parameters)

        step_2 = Search(mode=mode,
                        budget_threshold={"executions": 1500},
                        algorithm=HyperHeuristic(
                            algorithms=[
                                algorithm1,
                                Random(model=Uniform())
                            ],
                            generation_selector=WeightSelector([1 - 0.21, 0.21])
                        ),
                        results_include_models=False
                        )
    else:
        if setup != "random":
            random_search_budget = 75
            total_budget = 300
        else:
            random_search_budget = 300
            total_budget = 300

        if setup.startswith("discriminator_score"):
            if setup == "discriminator_score":
                random_mode = "uniform"
                model = Uniform()
            else:
                random_mode = "lhs"
                model = LHS({"samples": total_budget})
            step_1 = Search(mode=mode,
                            budget_threshold={"executions": random_search_budget},
                            algorithm=Random(model=model)
                            )
            step_2 = ScoreStep(mode=mode,
                               random_mode=random_mode,
                               budget_threshold={"executions": total_budget},
                               algorithm=OGAN(model=OGAN_Model(ogan_model_parameters["convolution"]),
                                              parameters=ogan_parameters)
                               )
        else:
            if setup == "default":
                model = Uniform()
            else:
                model = LHS({"samples": random_search_budget})
            step_1 = Search(mode=mode,
                            budget_threshold={"executions": random_search_budget},
                            algorithm=Random(model=model)
                            )
            step_2 = Search(mode=mode,
                            budget_threshold={"executions": total_budget},
                            algorithm=OGAN(model=OGAN_Model(ogan_model_parameters["convolution"]),
                                           parameters=ogan_parameters)
                            )

    if setup == "random":
        steps = [step_1]
    else:
        steps = [step_1, step_2]
    return steps


def get_step_factory():
    return step_factory


def test_at():
    critical_tests, all_tests, tester = generate_critical_tests(get)
