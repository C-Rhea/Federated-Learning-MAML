import matplotlib.pyplot as plt
def plot_series(x, ys, labels, path):
    plt.figure()
    for y,l in zip(ys,labels):
        plt.plot(x,y,label=l)
    plt.legend()
    plt.savefig(path)
    plt.close()

