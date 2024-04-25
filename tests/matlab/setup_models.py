import subprocess


def git(*args):
    return subprocess.check_call(['git'] + list(args))


# The models in this repository are needed to run the tests using matlab
git('clone', 'https://gitlab.abo.fi/aidoart/problems/archcomp24models.git', 'models')
