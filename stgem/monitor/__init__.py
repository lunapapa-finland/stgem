from stgem.features import FeatureVector

class Monitor(object):

    def __call__(self, obj: FeatureVector | dict, strict_horizon_check=True, scale=False) -> float:
        raise NotImplementedError

