import pandas as pd

def load_data(path: str) -> pd.DataFrame:

    try:

        if not path.exists():
            raise FileNotFoundError(f"File not found at {path}")
        else:
            data = pd.read_csv(path)

    except Exception as e:
        print(f"An error occurred while loading the data: {e}")
        

    return data