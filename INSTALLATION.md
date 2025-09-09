# stgem Installation

We recommend to use a virtual environment with Python version >= 3.11. Python version 3.11 has been tested and verified to work (August 2025) with stgem when communicating with MATLAB from Python.

## Installing pypi package

After setting up Python, run `pip3 install stgem` to download and install stgem from the pypi reposiroty.

## Installing from source code

* After setting up Python, install the required dependencies by running `pip3 install -r requirements.txt`.
* Run `pip3 install -e .` after which stgem is available as the Python module `stgem`.

# MATLAB Installation for stgem

* You need to obtain a license for Matlab from [https://mathworks.com/products/get-matlab.html](https://mathworks.com/products/get-matlab.html).
  * Note that you will have to create an account to obtain the license and to be able to download Matlab.
  * Version 2024a is verified to work correctly on the ARCH-COMP 2023 benchmarks.
* Download MATLAB for Linux and extract it.
  * Make sure the package `libpython3` is installed.
* Run `xhost +SI:localuser:root` and then `./install` as **root**.
  * Remember to run `xhost -SI:localuser:root` after the installation to remove access for the root user to the X server.
* Follow the installer's instructions.
* Make sure to install all Simulink packages.
* Certain benchmarks need certain toolboxes:
  * Control System Toolbox: F16 (ARCH-COMP-2023)
  * Deep Learning Toolbox: SC (ARCH-COMP-2023)
* Make sure to select symbolic link creation in the installer.
* After the installation has completed, run `python3 setup.py install`
  in `/usr/local/MATLAB/R2024a/extern/engines/python` (this is the default installation location; note version
  differences). If you are running this step as a nonroot user, you might need to (temporarily) set write permissions to
  the directiories `build` and `dist`.
  * If using a Python virtual environment you might have to use `sudo /home/<user>/stgem2/venv/bin/python setup.py install` to install Matlab in Python.
* If everything installed correctly, running `import matlab; import matlab.engine` in Python should execute without
  errors.
* To verify that the correct Matlab license was installed run the jupyter notebook `tests/demo/demo2.ipynb`.
* Notice that MATLAB support for Linux is flaky. For example, running several MATLAB instances in parallel computation
  might lead to silent crashes.

[0] [https://mathworks.com/matlabcentral/answers/1464434-why-is-the-linux-matlab-install-script-not-opening-the-installer-window](https://mathworks.com/matlabcentral/answers/1464434-why-is-the-linux-matlab-install-script-not-opening-the-installer-window)


```
