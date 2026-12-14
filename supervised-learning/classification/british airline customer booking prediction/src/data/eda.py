import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns; sns.set_theme()

from src.configs.config import PLOTS_DIR


def eda(data: pd.DataFrame) -> pd.DataFrame:

    '''
    explanatory data analysis

    checks:
        - shape of dataset
        - dataset information
        - missing values
        - duplicate records
        - summary statistics

    args:
        data (pd.DataFrame)

    returns:
        pd.DataFrame
    '''

    print('='*100)
    print(' '*40 + 'BRITISH AIRLINE CUSTOMER BOOKING PREDICTION')
    print('='*100)

    print(data.head(10))

    print(f'\n ==== SHAPE OF DATASET ==== \n {data.shape}')
    print(f'\n ==== DATASET INFORMATION ====  \n')
    print(data.info())
    print(f'\n ==== MISSING VALUES ==== \n {data.isnull().sum().sort_values(ascending=False)}')
    print(f'\n ==== DUPLICATE VALUES ==== \n {data.duplicated().sum()}')
    print(f'\n ==== SUMMARY STATISTICS ==== \n {data.describe()}')

    data.drop_duplicates(inplace=True)

    return data


def handle_outliers(data: pd.DataFrame) -> pd.DataFrame:

    """
        Handle outliers in the dataset using the IQR method.
        Visualize outliers
        Normalize outliers using log transformation

        Args:
            data (pd.DataFrame): The input data to handle outliers.

        Returns:
            pd.DataFrame: The data with outliers handled.
    """

    q1 = data.select_dtypes(include=[np.number]).quantile(0.25)
    q3 = data.select_dtypes(include=[np.number]).quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    print(f'\n ==== LOWER BOUND ==== \n {lower_bound}')    
    print(f'\n ==== UPPER BOUND ==== \n {upper_bound}')


    for col in data.select_dtypes(include=[np.number]).columns:
        mask = data[(data[col] < lower_bound[col]) & (data[col] > upper_bound[col])]
        count = mask.sum()
        print(f'\n ==== {col} - OUTLIERS ==== \n {count} | '
              f'bounds: {lower_bound[col]:.2f},  {upper_bound[col]:.2f} |'
              f'actual_min: {data[col].min():.2f}, actual_max: {data[col].max():.2f}')
            

    '''Visualizing outliers'''
    plt.figure(figsize=(15, 10))

    outliers = data.select_dtypes(include=[np.number])
    sns.boxplot(
        data=outliers,
        orient='h'   
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'outliers_boxplot.png')
    plt.close()



def transform_outliers(data: pd.DataFrame) -> pd.DataFrame:

    ''' Applying Log transformation to normalize the data'''
    
    data['length_of_stay'] = np.log1p(data['length_of_stay'])
    data['purchase_lead'] = np.log1p(data['purchase_lead'])

    return data