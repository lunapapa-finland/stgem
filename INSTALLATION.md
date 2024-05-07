# STGEM Installation

## Pip package
**TODO:** Update this if the package name ends up being different on pypi
`pip install stgem`

## Installing from a local repository

### Installing STGEM Python Module

* We recommend to use a virtual environment for Python version 3.9. The version 3.9 is currently (August 2022) needed for communicating with MATLAB from Python. If you do not intend to use MATLAB, later Python versions should work fine.
* After setuping Python, install the required dependencies: `pip3 install -r requirements.txt`
* Run `pip3 install -e .` after which STGEM is available as the Python module `stgem`.

### MATLAB Installation for STGEM

* Go to <https://mathworks.com/products/get-matlab.html>, click download, and create a MathWorks account using your university email.
* Version 2024a is verified to work correctly on the ARCH-COMP 2023 benchmarks.
* Download MATLAB for Linux and extract it.
* Run `./install` as root. If the installer does not appear, run `xhost +SI:localuser:root` prior to `./install`. See [0].
* Follow the installer's instructions.
* Make sure to install all Simulink packages.
* Certain benchmarks need certain toolboxes:
    * Control System Toolbox: F16 (ARCH-COMP-2023)
    * Deep Learning Toolbox: SC (ARCH-COMP-2023)
* Make sure to select symbolic link creation in the installer.
* After the installation has completed, run `python3 setup.py install` in `/usr/local/MATLAB/R2024a/extern/engines/python` (this is the default installation location; note version differences). If you are running this step as a nonroot user, you might need to (temporarily) set write permissions to the directiories `build` and `dist`.
* Make sure the package `libpython3` is installed in Ubuntu.
* If everything installed correctly, running `import matlab; import matlab.engine` in Python should execute without errors.
* Notice that MATLAB support for Linux is flaky. For example, running several MATLAB instances in parallel computation might lead to silent crashes.

[0] <https://mathworks.com/matlabcentral/answers/1464434-why-is-the-linux-matlab-install-script-not-opening-the-installer-window>

