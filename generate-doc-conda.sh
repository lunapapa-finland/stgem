#!/bin/bash

source /home/alikaya/miniconda3/etc/profile.d/conda.sh
conda activate stgem2

# Verify that the correct conda environment is activated
echo "Using Python from: $(which python)"
python -c "import sys; print('Python sys.path:', sys.path)"

PWD=$(pwd)
if echo "$PWD" | grep -Eqv "stgem2$"; then
  echo "This script should be run in the root directory of the project"
  exit 1
fi

# Clean
rm -rf docs/build


# Create .rst files for whole project
SPHINX_APIDOC_OPTIONS=members,show-inheritance # Automodule options
export SPHINX_APIDOC_OPTIONS
sphinx-apidoc -f -o docs/source -T .

# Build html files using the rst. files
/home/alikaya/miniconda3/envs/stgem2/bin/python -m sphinx -a -b html -c docs/source . docs/build/html
