import matplotlib.pyplot as plt
import seaborn as sns

from stgem.features import FeatureVector


def plot_multiple_tests_scatter(fv: FeatureVector, title, test_names, tests):
    """
    Plot multiple scatter plots of test results.

    Parameters:
    fv (FeatureVector): A feature vector containing the features to plot.
    title (str): The title of the overall figure.
    test_names (list of str): A list of names for each test.
    tests (list of dict): A list of dictionaries where each dictionary contains test results for features.

    The function creates scatter plots for each pair of features across multiple tests and displays them in a grid.
    """
    
    nv = len(fv._features) - 1
    nt = len(tests)

    sns.set_style("darkgrid")
    fig, ax = plt.subplots(nv, nt)
    fig.set_figheight(5 * nv)
    fig.set_figwidth(5 * nt)
    fig.suptitle(title)

    for r in range(1, len(fv._features)):
        description = fv._features[0].name + " - " + fv._features[r].name
        for i in range(len(tests)):
            ax[r - 1, i].set_title(test_names[i])
            ax[r - 1, i].scatter(tests[i][fv._features[0].name],
                                 tests[i][fv._features[r].name])
            ax[r - 1, i].set_xlabel(fv._features[0].name)
            ax[r - 1, i].set_ylabel(fv._features[r].name)
            ax[r - 1, i].set_xlim(fv._features[0].range[0], fv._features[0].range[1])
            ax[r - 1, i].set_ylim(fv._features[r].range[0], fv._features[r].range[1])

        r = r + 1
    plt.show()
