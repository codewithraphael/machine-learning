import time

from src.configs.config import (
    BASE_DIR,
    MODEL_DIR,
    DATA_DIR,
    PLOTS_DIR,
    CAT_COLS,
    NUM_COLS,
    TARGET_COL,
    REQUIRED_COLS,
    RANDOM_STATE,
    TEST_SIZE,
    THRESHOLD
)

from src.data.ingestion import load_data
from src.data.validation import validate_data
from src.data.eda import (
    eda,
    handle_outliers
)

from src.data.cleaning import transform_outliers

from src.data.visualization import (
    plot_pairplot,
    plot_heatmap
)

from src.data.preprocessing import preprocess_data
from src.models.selection import split_features
from src.models.train import train_models
from src.models.evaluate import evaluate_models


import warnings; warnings.filterwarnings("ignore")


def main():

    data = load_data(DATA_DIR)
    validate_data(data)
    data = eda(data)
    handle_outliers(data)
    data = transform_outliers(data)
    num_col = plot_pairplot(data)
    plot_heatmap(num_col)

    preprocessor = preprocess_data()

    x_train, x_test, y_train, y_test = split_features(data)

    trained_models = train_models(x_train, y_train, preprocessor)

    for name, pipe in trained_models.items():
        start_pred = time.time()
        evaluate_models(x_train, x_test, y_train, y_test, name, pipe)
        pred_time = time.time() - start_pred
        print(f'Evaluation Time:{pred_time:.4f} seconds')







if __name__ == "__main__":
    main()