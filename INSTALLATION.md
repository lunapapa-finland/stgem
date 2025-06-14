# STGEM Installation

We recommend to use a virtual environment for Python version >= 3.11. Version 3.11 is currently (May 2024) needed
  for communicating with MATLAB from Python. If you do not intend to use MATLAB, later Python versions should work.

## Installing pypi package

After setting up Python, run `pip3 install stgem` to download and install STGEM from the pypi reposiroty.

## Installing from source code

* After setting up Python, install the required dependencies by running `pip3 install -r requirements.txt`. 
* Run `pip3 install -e .` after which STGEM is available as the Python module `stgem`.

# MATLAB Installation for STGEM

* You need to obtain a license for Matlab from <https://mathworks.com/products/get-matlab.html>.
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

[0] <https://mathworks.com/matlabcentral/answers/1464434-why-is-the-linux-matlab-install-script-not-opening-the-installer-window>


# Developing STGEM

To setup your local dev environment, you will need the following tools.

1. [git](https://git-scm.com/) for code repository management.
2. [python](https://www.python.org/) to build and code in Keras.

The following commands checks the tools above are successfully installed. Note
that stgem requires at least Python version >= 3.11 to run.

```shell
git --version
python3 --version
```

Clone your forked repo to your local machine. Go to the cloned directory to
install the dependencies into the venv.

```shell
git clone your_repository_address
cd stgem2
pip3 install -r requirements.txt
```

A [Python virtual environment](https://docs.python.org/3/tutorial/venv.html)
(venv) is a powerful tool to create a self-contained environment that isolates
any change from the system level config. It is highly recommended to avoid any
unexpected dependency or version issue.

With the following commands, you create a new venv, named `venv_dir`.

```shell
mkdir venv_dir
python3 -m venv venv_dir
```

You can activate the venv with the following command. You should always run the
tests with the venv activated. You need to activate the venv every time you open
a new shell.

```shell
source venv_dir/bin/activate  # for linux or MacOS
venv_dir\Scripts\activate.bat  # for Windows
```

Make sure to install the requirements.

```shell
pip install -r requirements.txt
```

Optional packages include:

- matlabengine
    - Required to test Matlab models/scripts

The environment setup is completed.

### Runing tests

You can use pytest to run all the tests automatically:

```shell
pip3 install pytest
cd tests
pytest
```