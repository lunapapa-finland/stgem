#!/bin/sh

export PYTHONPATH=`pwd`
cd tests
pytest $@

