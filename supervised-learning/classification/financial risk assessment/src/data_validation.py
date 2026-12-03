import pandas as pd

from config import REQUIRED_COLUMNS


def  validate_data(data: pd.DataFrame) -> None:

    '''
    data validation

    checks:
        - missing values in data columns
        - dataset is not empty
        - missing values in dataset

    args:
        data (pd.DataFrame)

    return:
        None
    '''


    if data.empty:
        raise ValueError(f'dataset cannot be empty')

    for col in REQUIRED_COLUMNS:
        if col not in data.columns:
            raise ValueError(f'missing column {col} cannot be found in dataset')

        if data[col].isnull().any():
            raise ValueError(f'missing data found in {col}')
    
