from stgem.features import FeatureVector


class Monitor(object):
    def __call__(self, fv: FeatureVector) -> float:
        """Provide a fitness in the interval [0,1] """
        raise NotImplementedError
