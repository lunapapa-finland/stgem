from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.sut import SystemUnderTest
from stgem.testgenerator.diffusion.generator import Diffusion
from stgem.testsuitegenerator.wogan import WOGAN_Testsuitegenerator


class Diffusion_Testsuitegenerator(WOGAN_Testsuitegenerator):
    """Implements the Diffusion algorithm/test heuristic."""

    default_parameters = {
        "random_search_proportion": 5 / 150,
        "reset_each_training": False,
        "train_delay": 1,
    }

    def __init__(self,
                 sut: SystemUnderTest,
                 goal: Monitor,
                 limit: Limit,
                 parameters: dict = None):
        super().__init__(sut, goal, limit, parameters)
        self.generator_class = Diffusion


DiffusionAlgorithm = Diffusion_Testsuitegenerator
