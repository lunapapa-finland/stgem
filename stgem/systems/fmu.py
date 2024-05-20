from stgem.features import FeatureVector
from stgem.sut import SystemUnderTest
from fmpy import extract, read_model_description
import numpy as np

class FMU(SystemUnderTest):

    def __init__(self, model_file: str, inputs: FeatureVector, outputs: FeatureVector) -> None:
        super().__init__()

        if type(model_file) != str:
            raise Exception('Model file must be a string')
        if not isinstance(inputs, FeatureVector) or not isinstance(outputs, FeatureVector):
            raise TypeError('Inputs and outputs must be of type FeatureVector')

        self.inputs = inputs
        self.outputs = outputs
        self.model_file = model_file

        version=None
        description = read_model_description(model_file)

        # Value references
        self.output_vrs = {}
        self.input_vrs = {}
        for var in description.modelVariables:
            # Unsure if they're always named output and input, need to look at more models.
            # Reference models seem to always use input and output as names
            if var.name.startswith('output'):
                self.output_vrs[var.name] = var.valueReference
            if var.name.startswith('input'):
                self.input_vrs[var.name] = var.valueReference

        version = description.fmiVersion

        # The model class is used for model exchange FMUs, while the slave class
        # is used for cosimulation FMUs.
        # See https://modelon.com/blog/fmi-functional-mock-up-unit-types/
        if version == '1.0':
            from fmpy.fmi1 import FMU1Model, FMU1Slave
            Model = FMU1Slave if description.coSimulation else FMU1Model
        elif version == '2.0':
            from fmpy.fmi2 import FMU2Model, FMU2Slave
            Model = FMU2Slave if description.coSimulation else FMU2Model
        elif version.startswith('3.'):
            from fmpy.fmi3 import FMU3Model, FMU3Slave
            Model = FMU3Slave if description.coSimulation else FMU3Model
        else:
            raise Exception('Invalid FMU version')

        unzipdir = extract(model_file)
        identifier = description.coSimulation.modelIdentifier if description.coSimulation else description.modelExchange.modelIdentifier

        self.model = Model(guid=description.guid,
                           unzipDirectory=unzipdir,
                           modelIdentifier=identifier)

        self.model.instantiate()
        self.model.setupExperiment(startTime=0)
        self.model.enterInitializationMode()
        self.model.exitInitializationMode()

    def new_ifv(self) -> FeatureVector:
        return self.inputs()

    def new_ofv(self) -> FeatureVector:
        return self.outputs()

    def from_ifv_to_testinput(self, input_fv: FeatureVector):
        inputs = []
        for feature in input_fv:
            inputs.append(feature.synthesize_signal())
        return inputs

    def from_testouput_to_ofv(self, output) -> FeatureVector:
        fv = self.new_ofv()
        timestamps = output[0]
        values = output[1:]

        toSet = []
        for entry in values:
            toSet.append([timestamps, entry])

        fv.set(toSet)
        return fv

    def execute_test(self, test_input):
        results = []
        idx = 0
        timestamps = test_input[0][0]

        start_time = timestamps[0]
        stop_time = timestamps[-1]
        step = timestamps[1] - start_time
        time = start_time

        inputs = [input[1] for input in test_input]

        input_vrs = [self.input_vrs[i] for i in self.input_vrs]
        output_vrs = [self.output_vrs[o] for o in self.output_vrs]

        # Get initial state at time 0
        values = self.model.getReal(output_vrs)
        results.append((time, *values))

        while time < stop_time:
            real = [i[idx] for i in inputs]
            self.model.setReal(input_vrs, real)
            self.model.doStep(currentCommunicationPoint=time, communicationStepSize=step)
            time += step
            idx += 1

            values = self.model.getReal(output_vrs)
            results.append((time, *values))

        return np.asarray(results).T

    def __del__(self):
        # Free the model resources
        self.model.terminate()
        self.model.freeInstance()