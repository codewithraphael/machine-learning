import pandas as pd

def load_data(path: str) -> pd.DataFrame:


    '''
    data loading function

    Args:
        path (str): path to the data file

    checks:
        - if the file exists at the given path
        - if the file can be read as a CSV

    Returns:
        pd.DataFrame: loaded data

    '''

    try:

        if not path.exists():
            raise FileNotFoundError(f"File not found at {path}")
        else:
            data = pd.read_csv(path)

    except Exception as e:
        print(f"An error occurred while loading the data: {e}")
        

    return data