import math
import os

import numpy as np

from stgem.features import FeatureVector, Real, RealVector, Signal
from stgem.sut import SystemUnderTest

try:
    import matlab
    import matlab.engine
except ImportError:
    raise Exception("Error importing Python Matlab engine.")


# NOTE: Unused, to be removed
class Matlab_Simulink_Signal(SystemUnderTest):
    """Generic class for using Matlab Simulink models using signal inputs."""

    def __init__(self, parameters):
        super().__init__()

        self.parameters = parameters
        mandatory_parameters = ["simulation_time", "sampling_step", "model_file"]
        for p in mandatory_parameters:
            if p not in self.parameters:
                raise Exception("Parameter '{}' not specified.".format(p))

        # How often input signals are sampled for execution (in time units).
        self.steps = int(self.simulation_time // self.sampling_step)

        if not os.path.exists(self.model_file + ".mdl") and not os.path.exists(self.model_file + ".slx"):
            raise Exception("Neither '{0}.mdl' nor '{0}.slx' exists.".format(self.model_file))

    def setup_matlab(self):
        # As setting Matlab takes some time, we only spend this time if really
        # needed.
        self.MODEL_NAME = os.path.basename(self.model_file)
        # Initialize the Matlab engine (takes a lot of time).
        self.engine = matlab.engine.start_matlab()
        # The path for the model file.
        self.engine.addpath(os.path.dirname(self.model_file))
        # Get options for the model (takes a lot of time).
        model_opts = self.engine.simget(self.MODEL_NAME)
        # Set the output format of the model.
        # TODO: Should this be done for models other than AT?
        self.model_opts = self.engine.simset(model_opts, "SaveFormat", "Array")
        # Figure out if we have a fixed-step solver or a variable-step solver.
        self.variable_step = self.model_opts["Solver"].lower().startswith("variablestep")

    def __del__(self):
        if hasattr(self, "engine"):
            self.engine.quit()

    def _execute_test_simulink(self, timestamps, signals):
        """Execute a test with the given input signals."""

        if not hasattr(self, "engine"):
            self.setup_matlab()

        # Setup the parameters for Matlab.
        simulation_time = matlab.double([0, timestamps[-1]])
        model_input = matlab.double(np.row_stack((timestamps, *signals)).T.tolist())

        """
        Output formats depends on the solver.

        Fixed-step solver:
        -----------------------------------------------------------------------
        Since the simulation steps are known in advance, Matlab can put the
        outputs in a matrix with columns time, output1, output2, ... This means
        that three values are returned timestamps, internal state, and the
        output matrix.

        Variable-step solver:
        -----------------------------------------------------------------------
        Since the simulation timesteps are not known in advance, the size of
        the matrix described is not known. Here Matlab returns 2 + outputs
        arrays. The first has the timesteps, the second is the internal state,
        and the remaining are the outputs.
        """

        # Run the simulation.
        if self.variable_step:
            output = self.engine.sim(self.MODEL_NAME, simulation_time, self.model_opts, model_input,
                                     nargout=self.odim + 2)
            out_timestamps = output[0]

            result = np.zeros(shape=(self.odim, len(output[0])))
            for i in range(self.odim):
                result[i] = np.asarray(output[2 + i]).flatten()
        else:
            out_timestamps, _, data = self.engine.sim(self.MODEL_NAME, simulation_time, self.model_opts, model_input,
                                                      nargout=self.odim)
            data = np.asarray(data)

            # Reshape the data.
            result = np.zeros(shape=(self.odim, len(out_timestamps)))
            for i in range(self.odim):
                result[i] = data[:, i]

        output_timestamps = np.array(out_timestamps).flatten()

        return SUTOutput(result, output_timestamps, None, None)


# NOTE: Unused, to be removed
class Matlab_Simulink(Matlab_Simulink_Signal):
    """Generic class for using Matlab Simulink models using piecewise constant
    inputs. We assume that the input is a vector of numbers in [-1, 1] and that
    the first K1 numbers specify the pieces of the first signal, the next K2
    numbers the second signal, etc. The numbers K1, K2, ... are determined by
    the simulation time and the lengths of time intervals during which the
    signal must stay constant. This is controlled by the SUT parameter
    time_slices which is a list of floats."""

    def __init__(self, parameters):
        try:
            super().__init__(parameters)
        except:
            raise

        self.input_type = "vector"

        mandatory_parameters = ["time_slices", "simulation_time", "sampling_step"]
        for p in mandatory_parameters:
            if not p in self.parameters:
                raise Exception("Parameter '{}' must be defined for piecewise constant signal inputs.".format(p))

        # How many inputs we have for each input signal.
        self.pieces = [math.ceil(self.simulation_time / time_slice) for time_slice in self.time_slices]

        self.has_been_setup = False

    def setup(self):
        super().setup()

        if self.has_been_setup: return

        if not len(self.time_slices) == self.idim:
            raise Exception("Expected {} time slices, found {}.".format(self.idim, len(self.time_slices)))

        self.N_signals = self.idim
        self.idim = sum(self.pieces)

        self.descaling_intervals = []
        for i in range(len(self.input_range)):
            for _ in range(self.pieces[i]):
                self.descaling_intervals.append(self.input_range[i])

        self.has_been_setup = True

    def _execute_test(self, test):
        denormalized = self.descale(test.inputs.reshape(1, -1), self.descaling_intervals).reshape(-1)

        # Common timestamps to all input signals.
        timestamps = np.array([i * self.sampling_step for i in range(self.steps + 1)])
        # Signals.
        signals = np.zeros(shape=(self.N_signals, len(timestamps)))
        offset = 0
        for i in range(self.N_signals):
            idx = lambda t: int(t // self.time_slices[i]) if t < self.simulation_time else self.pieces[i] - 1
            signal_f = lambda t: denormalized[offset + idx(t)]
            signals[i] = np.asarray([signal_f(t) for t in timestamps])
            offset += self.pieces[i]

        test.input_timestamps = timestamps
        test.input_denormalized = signals

        # Execute the test.
        return self._execute_test_simulink(timestamps, signals)


class Matlab(SystemUnderTest):
    """Generic class for using Matlab m files or simulink models."""

    """
    Currently we assume the following. The model_file parameter is either a
    Matlab function with the same name (function statement on the first line) or
    the name of a simulink model.
    In the case of a function:
        It takes as its input a sequence of floats or signals. This is specified by
        setting the parameter 'input_type' to 'vector' or 'signal'. Similarly the
        output of the Matlab function is specified by setting the parameter
        'output_type' to have value 'vector' or 'signal'.

        Currently we assume that if the Matlab function expects signals as inputs,
        then the Matlab function's argument is U, a data matrix such that its first
        column corresponds to the timestamps, second column to the first signal
        etc.

    If an initializer Matlab program needs to be run before calling the actual
    function, this is accomplished by giving the program file (without the
    extension .m) as the parameter 'init_model_file'. This program is called
    with nargout=0 and we assume that it needs to be run only once.
    """

    def __init__(self, parameters):
        super().__init__()

        self.parameters = parameters
        mandatory_parameters = ["model_file", "input_type", "output_type"]
        for p in mandatory_parameters:
            if not p in self.parameters:
                raise Exception("Parameter '{}' not specified.".format(p))

        # Model file can be an actual model or a script that runs the model
        if not os.path.exists(self.model_file + ".m") and not os.path.exists(
                self.model_file + '.mdl') and not os.path.exists(self.model_file + '.slx'):
            raise Exception("The file '{}.(m | mdl | slx)' does not exist.".format(self.model_file))

        self.script = False
        if os.path.exists(self.model_file + '.m'):
            # Indicate that the model file is a script
            self.script = True
        if "init_model_file" in self.parameters and not os.path.exists(self.init_model_file + ".m"):
            raise Exception("The file '{}.m' does not exist.".format(self.init_model_file))

        if not self.input_type.lower() in ["vector", "piecewise constant signal", "signal"]:
            raise Exception("Unknown Matlab call input type '{}'.".format(self.input_type))
        if not self.output_type.lower() in ["vector", "signal"]:
            raise Exception("Unknown Matlab call output type '{}'.".format(self.output_type))

        if self.input_type == "piecewise constant signal":
            mandatory_parameters = ["time_slices", "simulation_time", "sampling_step"]
            for p in mandatory_parameters:
                if not p in self.parameters:
                    raise Exception("Parameter '{}' must be defined for piecewise constant signal inputs.".format(p))

            # How often input signals are sampled for execution (in time units).
            self.steps = int(self.simulation_time / self.sampling_step)
            # How many inputs we have for each input signal.
            self.pieces = [math.ceil(self.simulation_time / time_slice) for time_slice in self.time_slices]

        self.idim = len(self.inputs)
        self.odim = len(self.outputs)
        self.has_been_setup = False

    # TODO: Update this to use annotations after getting it to work
    def new_ifv(self):
        features = []

        for idx in range(len(self.inputs)):
            minimum = self.input_range[idx][0]
            maximum = self.input_range[idx][1]
            name = self.inputs[idx]
            if 'signal' in self.input_type.lower():
                feature = Signal(name=name, min_value=minimum, max_value=maximum,
                                 N_control_points=self.pieces[idx],
                                 sampling_period=self.sampling_step)
            else:
                feature = Real(name=name, min_value=minimum, max_value=maximum)
            features.append(feature)

        return FeatureVector(name='input', features=features)

    def new_ofv(self, signal: bool) -> FeatureVector:
        features = []
        for idx in range(len(self.outputs)):
            minimum = self.output_range[idx][0]
            maximum = self.output_range[idx][1]
            name = self.outputs[idx]
            if signal:
                feature = Signal(name=name, min_value=minimum, max_value=maximum)
            else:
                feature = Real(name=name, min_value=minimum, max_value=maximum)
            features.append(feature)
        return FeatureVector(name='output', features=features)

    def from_ifv_to_testinput(self, input_fv: FeatureVector):
        return [input_fv[name] for name in self.inputs]

    def from_testouput_to_ofv(self, output) -> FeatureVector:
        values, timestamps = output
        fv = self.new_ofv(timestamps is not None)
        assert len(values) == len(self.outputs), "Output dimension mismatch"

        toSet = []
        for idx in range(len(values)):
            assert len(values[idx]) == len(timestamps), 'Length of values and timestamps do not match'
            toSet.append([timestamps, values[idx]] if timestamps is not None else values[idx])

        fv._set(toSet)
        return fv

    def setup_matlab(self):
        # As setting Matlab takes some time, we only spend this time if really
        # needed.
        self.MODEL_NAME = os.path.basename(self.model_file)
        self.INIT_MODEL_NAME = os.path.basename(self.init_model_file) if "init_model_file" in self.parameters else None

        # Initialize the Matlab engine (takes a lot of time).
        self.engine = matlab.engine.start_matlab()
        # The paths for the model files.
        self.engine.addpath(os.path.dirname(self.model_file))
        if self.INIT_MODEL_NAME is not None:
            self.engine.addpath(os.path.dirname(self.init_model_file))

        # If the model is a script, save the function
        if self.script:
            self.matlab_func = getattr(self.engine, self.MODEL_NAME)
        else:  # Else store the info about the simulation
            model_opts = self.engine.simget(self.MODEL_NAME)
            self.model_opts = self.engine.simset(model_opts, 'SaveFormat', 'Array')
            self.variable_step = self.model_opts['Solver'].lower().startswith('variablestep')

        # Run the initializer program.
        if self.INIT_MODEL_NAME is not None:
            init = getattr(self.engine, self.INIT_MODEL_NAME)
            init(nargout=0)

    def setup(self):
        # super().setup()

        if self.has_been_setup: return

        # Adjust the SUT parameters if the input is a piecewise constant signal.
        if self.input_type == "piecewise constant signal":
            if not len(self.time_slices) == self.idim:
                raise Exception("Expected {} time slices, found {}.".format(self.idim, len(self.time_slices)))

            self.N_signals = self.idim
            self.idim = sum(self.pieces)

            self.descaling_intervals = []
            for i in range(len(self.input_range)):
                for _ in range(self.pieces[i]):
                    self.descaling_intervals.append(self.input_range[i])

        self.setup_matlab()
        self.has_been_setup = True

    def __del__(self):
        if hasattr(self, "engine"):
            self.engine.quit()

    def _execute_vector_vector(self, test):
        if not hasattr(self, "engine"):
            self.setup_matlab()

        # Matlab does not like numpy data types, so we convert to floats.
        matlab_result = self.matlab_func(*(float(x) for x in test), nargout=self.odim)
        matlab_result = np.asarray(matlab_result)

        return (matlab_result, None)

    def _execute_vector_signal(self, inputs):
        if not hasattr(self, "engine"):
            self.setup_matlab()

        matlab_result = self.matlab_func(*(float(x) for x in inputs), nargout=self.odim + 1)
        output_timestamps = np.asarray(matlab_result[0]).flatten()
        data = np.asarray(matlab_result[1])

        # Reshape the data.
        output_signals = np.zeros(shape=(self.odim, len(output_timestamps)))
        for i in range(self.odim):
            output_signals[i] = data[:, i]

        return (output_signals, output_timestamps)

    def _execute_signal_vector(self, timestamps, signals):
        if not hasattr(self, "engine"):
            self.setup_matlab()

        # Prepare the input signals to a format expected by Matlab; see
        # above.
        model_input = matlab.double(np.column_stack((timestamps, *signals)).tolist())

        matlab_result = self.matlab_func(model_input, nargout=self.odim)

        return (matlab_result, None)

    def _execute_signal_signal(self, timestamps, signals):
        if not hasattr(self, "engine"):
            self.setup_matlab()

        # Prepare the input signals to a format expected by Matlab; see
        # above.
        model_input = matlab.double(np.column_stack((timestamps, *signals)).tolist())

        if self.script:
            matlab_result = self.matlab_func(model_input, nargout=2)
            output_timestamps = np.asarray(matlab_result[0]).flatten()
            data = np.asarray(matlab_result[1])

            # Reshape the data.
            output_signals = np.zeros(shape=(self.odim, len(output_timestamps)))
            for i in range(self.odim):
                output_signals[i] = data[:, i]
        else:  # Simulink
            """
            Output formats depends on the solver.

            Fixed-step solver:
            -----------------------------------------------------------------------
            Since the simulation steps are known in advance, Matlab can put the
            outputs in a matrix with columns time, output1, output2, ... This means
            that three values are returned timestamps, internal state, and the
            output matrix.

            Variable-step solver:
            -----------------------------------------------------------------------
            Since the simulation timesteps are not known in advance, the size of
            the matrix described is not known. Here Matlab returns 2 + outputs
            arrays. The first has the timesteps, the second is the internal state,
            and the remaining are the outputs.
            """
            simulation_time = matlab.double([timestamps[0], timestamps[-1]])
            if self.variable_step:
                matlab_result = self.engine.sim(self.MODEL_NAME, simulation_time, self.model_opts,
                                                model_input, nargout=self.odim + 2)
                output_timestamps = matlab_result[0]
                output_signals = np.zeros(shape=(self.odim, len(output_timestamps)))
                for idx in range(self.odim):
                    output_signals[idx] = np.asarray(matlab_result[2 + idx]).flatten()
            else:
                matlab_result = self.engine.sim(self.MODEL_NAME, simulation_time, self.model_opts,
                                                model_input, nargout=self.odim)
                output_timestamps = matlab_result[0]
                data = np.asarray(matlab_result[2])
                output_signals = np.zeros(shape=(self.odim, len(output_timestamps)))
                for idx in range(self.odim):
                    output_signals[idx] = data[:, idx]

        output_timestamps = np.array(output_timestamps).flatten()
        return (output_signals, output_timestamps)

    # NOTE: (WIP) Just trying to make this work for now
    def execute_test(self, inputs: list[float]):
        # TODO: Add error handling in case of wrong input or Matlab errors.

        if self.input_type == "vector":
            # test.input_denormalized = self.descale(test.inputs.reshape(1, -1), self.input_range).reshape(-1)

            if self.output_type == "vector":
                return self._execute_vector_vector(inputs)
            else:
                return self._execute_vector_signal(inputs)
        else:
            # If we have a piecewise constant signal, convert the input vector
            # to a constant signal.
            if self.input_type == "piecewise constant signal":
                # denormalized = self.descale(test.inputs.reshape(1, -1), self.descaling_intervals).reshape(-1)
                # denormalized = np.asarray(inputs).reshape(-1)

                # Common timestamps to all input signals.
                timestamps = np.array([i * self.sampling_step for i in range(self.steps + 1)])
                # Signals.
                signals = np.zeros(shape=(self.N_signals, len(timestamps)))
                offset = 0
                for i in range(self.N_signals):
                    idx = lambda t: int(t // self.time_slices[i]) if t < self.simulation_time else self.pieces[i] - 1
                    signal_f = lambda t: inputs[i][idx(t)]
                    signals[i] = np.asarray([signal_f(t) for t in timestamps])
                    offset += self.pieces[i]

            else:
                timestamps = np.array([i * self.sampling_step for i in range(self.steps + 1)])
                signals = inputs

            if self.output_type == "vector":
                return self._execute_signal_vector(timestamps, signals)
            else:
                return self._execute_signal_signal(timestamps, signals)

    # For compatibility while rewriting
    # TODO: Remove?
    def __getattr__(self, name):
        if "parameters" in self.__dict__:
            if name in self.parameters:
                return self.parameters.get(name)

        raise AttributeError(name)
