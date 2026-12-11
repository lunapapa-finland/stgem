# Developing stgem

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

## Runing tests

Install the test tools and run the whole suite in parallel from the repository root:

```shell
pip3 install pytest pytest-xdist
./run-tests.sh
```

The tests under `tests/` mirror the `stgem` package:

| Folder | What it tests |
|---|---|
| `tests/core` | features, limits, RNG, search space, SUT wrappers, resume, export |
| `tests/monitor` | STL parsing and robustness |
| `tests/system` | SUT adapters (FMU, Gym) |
| `tests/testgenerator` | the generator models on their own (OGAN, WOGAN, diffusion, random) |
| `tests/testsuitegenerator` | end-to-end runs per method; `gllmpro/` holds the LLM benchmarks |
| `tests/task` | the high-level API (`falsify`, `generate_critical_tests`, offline generation) |
| `tests/examples` | demo scenarios |

Shared fixtures live in `tests/conftest.py`. Use markers and paths to run a subset:

```shell
./run-tests.sh -m "not slow"            # quick check, a few seconds
./run-tests.sh -m "not benchmark"       # everything except the long benchmarks
./run-tests.sh tests/monitor            # one area
./run-tests.sh -n 0 tests/monitor/test_stl.py   # one file, serially
```

Tests that take more than ~10 s are marked `@pytest.mark.slow`. The arch-comp benchmark is skipped
unless the `archcomp24models` repository is cloned as `models/` in the repository root.


# Contributing to stgem

Follow these steps to submit your code contribution.

## Step 1. Open an issue, create a pull request

Before making any changes, we recommend opening an issue (if one doesn't already
exist) and discussing your proposed changes. This way, we can give you feedback
and validate the proposed changes.

If the changes are minor (simple bug fix or documentation fix), then feel free
to open a PR without discussion.

1. Select the [GitHub issue](https://github.com/stgem2/stgem/issues) that you plan to work on. If there is no issue,
   create one.
2. Comment on the issue that you are working on it (maintainers can assign it to you).
3. Fork the repository, create a branch for the issue and open a draft pull request. You can do that even before you
   start coding.

## Step 2. Make code changes

To make code changes, you need to fork the repository. You will need to setup a
development environment and run the unit tests. This is covered in section
"Setup environment".

4. Work on your issue. Commit often and write describe commit messages You should commit at least at the end of each
   working day, even if the code is not complete. This way you will get constant feedback on your task.
5. If you have questions or comments it is better to write them in the GitHub issue page. This way you will get a
   detailed answer in written.
6. Always document your code and write automatic tests. Tests in the top-level `tests` folders are executed
   automatically by the continuous integration system (GitHub Actions). You can see the results in the checks of your
   pull request and in the repository's Actions tab.
7. You should watch for changes in the main branch, specially if you work in the same branch for many days. Merge
   updates from main to your branch often. This way you simplify the integration work in the future.

## Step 3. Mark the pull request as ready

8. Once your task is ready, mark the pull request as `Ready for review`.

A reviewer will review the pull request and provide comments. There may be several rounds of comments and code changes
before merge pull request gets
approved by the reviewer.

## Step 4. Merge into Main

Once the pull request is approved, the reviewer will take care of the merging.

## Reporting errors

If you want to report an error please make sure that your report contains the following information:

1. Where to find your code, for example a link to a GitHub commit page.
2. The command that you are running from your shell. If the error seems to be related to missing files or modules or
   module import errors, report the directory from where you are running that command and your `PYTHONPATH` environment
   variable.
3. The error stack trace and / or relevant program output. Use a format that is easy to read. In Markdown you can use
   triple backticks for code blocks.

This information is really useful for us to reproduce the errors and try to solve it.
