import pandas as pd

from config import REQUIRED_COLUMNS

def clean_data(data: pd.DataFrame) -> pd.DataFrame:


    '''
    data cleaning

    checks:
        - rename column names
        - strip columns names for spaces and replace with underscore
        - change column names to lowercase


    args:
        data (pd.DataFrame)

    returns:
        data (pd.DataFrame)
    '''

    data = data.rename(
        columns={
            col: col.lower().replace(' ', '_').replace('-', '_').strip()
            for col in REQUIRED_COLUMNS
            if col in data
        }
    )

    print(f'\n ===== CLEANED COLUMN NAMES ===== \n')
    print(data.columns)

    return data