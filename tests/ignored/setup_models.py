import os.path
import subprocess

FOLDER = 'models'


def git(*args):
    return subprocess.check_call(['git'] + list(args))


if not os.path.exists(FOLDER):
    # The models in this repository are needed to run the tests using matlab
    git('clone', 'https://gitlab.abo.fi/aidoart/problems/archcomp24models.git', FOLDER)
else:
    git('-C', FOLDER, 'pull')
