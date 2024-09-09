from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.limit import TestCount
from stgem.system.matlab import Matlab
from stgem.task import falsify

powertrain = Matlab(
    init_model_file="afc/init_powertrain",
    model_file="afc/run_powertrain",
    inputs=FeatureVector(features=[
        PiecewiseConstantSignal(
            name="THROTTLE",
            min_value=0, max_value=61.2,
            piece_durations=[5] * 10, sampling_period=0.01),
        PiecewiseConstantSignal(
            name="ENGINE",
            min_value=900, max_value=1100,
            piece_durations=[50], sampling_period=0.01)
    ]),
    outputs=FeatureVector(features=[
        Signal("MU", min_value=-1, max_value=1),
        Signal("MODE", min_value=0, max_value=1)
    ])
)

formula = """
 always[11,50](
  ( (THROTTLE <  8.8) and (eventually[0,0.10](THROTTLE > 40.0)) or 
    (THROTTLE > 40.0) and (eventually[0,0.10](THROTTLE < 8.8))
  ) -> always[1,5](|MU| < 0.008)) 
"""
falsify(sut=powertrain, formula=formula, limit=TestCount(350))
