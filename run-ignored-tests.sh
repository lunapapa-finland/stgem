#!/bin/sh

# For running tests in the ignored folder that are ignored by the CI system

export PYTHONPATH=`pwd`
cd tests
pytest ignored
