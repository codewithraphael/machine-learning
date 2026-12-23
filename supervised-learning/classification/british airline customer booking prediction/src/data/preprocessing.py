from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

from src.configs.config import NUM_COLS, CAT_COLS


def preprocess_data():

    preprocessor = ColumnTransformer(
        [
            (
                'num',
                StandardScaler(),
                NUM_COLS
            ),

            (
                'cat',
                OneHotEncoder(handle_unknown='ignore'),
                CAT_COLS
            )
        ]
    )

    return preprocessor