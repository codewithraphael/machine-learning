import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from imblearn.over_sampling import SMOTE

from config import CAT_COLUMNS, NUM_COLUMNS, RANDOM_STATE, TARGET_COLUMN


def feature_selection(data):

    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train)
    y_test = label_encoder.transform(y_test)

    return X_train, X_test, y_train, y_test


def preprocess_data():

    transformer = ColumnTransformer([

        (
            'num', 
            Pipeline([
                ('imputer', SimpleImputer(strategy='mean')),
                ('scaler', StandardScaler())
            ]), NUM_COLUMNS
        ),


        (
            'cat',
            Pipeline([
                ('encoder', OneHotEncoder(handle_unknown='ignore'))
            ]), CAT_COLUMNS
        )
    ])

    return transformer