#!/bin/sh

PWD=`pwd`
if echo "$PWD" | grep -Eqv "stgem2$"
  then
    echo "This script should be run in the root directory of the project"
    exit 1
fi

# Clean
rm -r docs/build

cd docs/source/files
jupyter nbconvert test.ipynb --to notebook --execute
jupyter nbconvert test.ipynb --to markdown
cd ../../..

# Create .rst files for whole project
SPHINX_APIDOC_OPTIONS=members,show-inheritance # Automodule options
export SPHINX_APIDOC_OPTIONS
sphinx-apidoc -f -o docs/source -T .

# Build html files using the rst. files
sphinx-build -a -b html -c docs/source . docs/build/html