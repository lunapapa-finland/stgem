from stgem.featurevector import Feature, FeatureVector, Real
import numpy as np

class SystemUnderTest:

    def input_featurevector(self) -> FeatureVector:
        raise NotImplementedError

    def output_featurevector(self) -> FeatureVector:
        raise NotImplementedError

    def from_inputfv_to_testinput(self, input_fv: FeatureVector):
        raise NotImplementedError

    def from_testoutput_to_outputfv(self, output) -> FeatureVector:
        raise NotImplementedError

    def execute_test_fv(self, input_fv):
        test_input = self.from_inputfv_to_testinput(input_fv)
        test_output = self.execute_test(test_input)
        output_fv = self.from_testoutput_to_outputfv(test_output)
        return output_fv

    def execute_test(self,test):
        raise NotImplementedError

    # TODO add episodic interface
    def reset_sytem(self):
        raise NotImplementedError

    def execute_test_step(self, input_fv, step):
        raise NotImplementedError

class PythonFunctionSystemUnderTest(SystemUnderTest):

    def __init__(self, function):
        SystemUnderTest.__init__(self)

        self.input_components=[]
        self.output_components=[]

        self.function = function

        for k, v in self.function.__annotations__.items():
            if k != "return":
                add_to=  self.input_components
            else:
                add_to = self.output_components

            if type(v)==list or type(v)==tuple:
                # multple return parameters as list
                assert k == "return", "Only return values can be defined as a sequence of features"
                for f in v:
                    assert f._name != "", "Feature should have a name"
                    add_to.append(f)
            else:
                assert isinstance(v,Feature), "Type annotation should be a Feature"
                if v._name=="":
                    # use parameter name or "return" as name
                    v._name=k
                add_to.append(v)

        assert len(self.output_components) == 1, "Missing annotation for the return value"

    def execute_test_fv(self,input_fv):
        test = self.from_inputfv_to_testinput(input_fv)
        output = self.function(*test)
        output_fv = self.from_testoutput_to_outputfv(output)
        return output_fv

    def input_featurevector(self) -> FeatureVector:
        return FeatureVector(features=self.input_components)

    def output_featurevector(self) -> FeatureVector:
        return FeatureVector(features=self.output_components)

    def from_inputfv_to_testinput(self, input_fv: FeatureVector):
        return input_fv._values

    def from_testoutput_to_outputfv(self, output) -> FeatureVector:
        if np.isscalar(output):
            output=[output]

        output_fv = FeatureVector(values=output, features=self.output_components)

        return output_fv


def as_SystemUnderTest(sut_or_function):
    if isinstance(sut_or_function, SystemUnderTest):
        return sut_or_function
    else:
        return PythonFunctionSystemUnderTest(sut_or_function)
