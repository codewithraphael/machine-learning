import pandas as pd

def load_data(filepath) -> pd.DataFrame:


    '''
    data loading function

    Args:
        filepath (str): path to the data file

    checks:
        - if the file exists at the given path
        - if the file can be read as a CSV

    Returns:
        pd.DataFrame: loaded data

    '''


    if not filepath.exists():
        
        raise FileNotFoundError(f"File not found at {filepath}")
    else:

        data = pd.read_csv(filepath, encoding="ISO-8859-1")


    return data