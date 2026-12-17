import pandas as pd

from sklearn.model_selection import train_test_split

from src.configs.config import TARGET_COL, RANDOM_STATE, TEST_SIZE


def split_features(data: pd.DataFrame) -> pd.DataFrame:

    x = data.drop(TARGET_COL, axis=1)
    y = data[TARGET_COL]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return x_train, x_test, y_train, y_test