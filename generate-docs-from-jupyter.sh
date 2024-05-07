#!/bin/sh

PWD=`pwd`
if echo "$PWD" | grep -Eqv "stgem2$"
  then
    echo "This script should be run in the root directory of the project"
    exit 1
fi

export PYTHONPATH=$PWD
cd docs/source/files
for N in *.ipynb
do
  jupyter nbconvert $N --execute --to markdown
done
cd ../../..

