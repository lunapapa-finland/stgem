from stgem.features import FeatureVector


class Monitor(object):
    def __call__(self, lfv: list[FeatureVector]) -> float:
        """Provide a fitness in the interval [0,1] """
        raise NotImplementedError
