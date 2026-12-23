import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns; sns.set_theme()

from src.configs.config import PLOTS_DIR


def plot_pairplot(data: pd.DataFrame) -> pd.DataFrame:

    '''
    visualizing numerical distribution of the data

    args:
        data: pd.DataFrame

    checks:
        - pairplot distribution
        - correlation heatmap
    '''

    num_col = data.select_dtypes(include='number')
    plot_data = num_col.sample(n=min(len(num_col), 2_000), random_state=42)

    grid = sns.pairplot(
        plot_data,
        kind='scatter',
        diag_kind='hist',
        corner=True,
        plot_kws={'alpha': 0.3, 's': 8}
    )
    grid.figure.tight_layout()
    grid.savefig(PLOTS_DIR / 'pairplot_distribution.png')
    plt.close(grid.figure)

    return num_col


def plot_heatmap(num_col: pd.DataFrame) -> None:

    ''' correlation heatmap matrix'''

    corr_matrix = num_col.corr()

    plt.figure(figsize=(20, 15))

    sns.heatmap(
        corr_matrix,
        annot=True,
        linewidths=0.5,
        cmap='viridis'
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'correlation_heatmap.png')
    plt.close()