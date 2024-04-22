import matplotlib.pyplot as plt
import seaborn as sns

from stgem.features import FeatureVector


def plot_multiple_tests_scatter(fv: FeatureVector, title, test_names, tests):
    nv = len(fv._features) - 1
    nt = len(tests)

    sns.set_style("darkgrid")
    fig, ax = plt.subplots(nv, nt)
    fig.set_figheight(5 * nv)
    fig.set_figwidth(5 * nt)
    fig.suptitle(title)

    for r in range(1, len(fv._features)):
        description = fv._features[0]._name + " - " + fv._features[r]._name
        for i in range(len(tests)):
            ax[r - 1, i].set_title(test_names[i])
            ax[r - 1, i].scatter(tests[i][fv._features[0]._name],
                                 tests[i][fv._features[r]._name])
            ax[r - 1, i].set_xlabel(fv._features[0]._name)
            ax[r - 1, i].set_ylabel(fv._features[r]._name)
            ax[r - 1, i].set_xlim(fv._features[0]._ranges()[0], fv._features[0]._ranges()[1])
            ax[r - 1, i].set_ylim(fv._features[r]._ranges()[0], fv._features[r]._ranges()[1])

        r = r + 1
    plt.show()
