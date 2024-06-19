#!/bin/bash

# Function to find the Conda path and source the appropriate script
find_conda() {
  if command -v conda &> /dev/null; then
    CONDA_PATH=$(dirname $(dirname $(command -v conda)))
    source "$CONDA_PATH/etc/profile.d/conda.sh"
  else
    echo "Conda not found. Please install Conda first."
    exit 1
  fi
}

# Function to check if a Conda environment exists
conda_env_exists() {
  conda info --envs | grep -q "^\s*$1\s"
}

# Set the environment name
ENV_NAME="stgem2"

# Source the Conda environment if exists.
find_conda

# Activate target conda env if exist.
if conda_env_exists $ENV_NAME; then
  conda activate $ENV_NAME
  echo "Conda Env: $ENV_NAME exists."
else
  echo "Could not find conda environment: $ENV_NAME"
  echo "You can list all discoverable environments with 'conda info --envs'."
  exit 1
fi

# Check the Path to run SPHINX Build
PWD=$(pwd)
if echo "$PWD" | grep -Eqv "stgem2$"; then
  echo "This script should be run in the root directory of the project"
  exit 1
fi

# Clean
rm -rf docs/build


# Create .rst files for whole project
# SPHINX_APIDOC_OPTIONS=members,show-inheritance # Automodule options
# export SPHINX_APIDOC_OPTIONS
# sphinx-apidoc -f -o docs/source -T .

# Build html files using the rst. files
python -m sphinx -a -b html -c docs/source . docs/build/html
