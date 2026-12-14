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
    VAL_SIZE
)

from src.data.ingestion import load_data
from src.data.validation import validate_data
from src.data.eda import (
    eda,
    handle_outliers,
    transform_outliers
)

from src.data.cleaning import transform_outliers

from src.data.visualization import (
    plot_pairplot,
    plot_heatmap
)

from src.data.preprocessing import preprocess_data


#from src.models.selection import select_features
#from src.models.train import train_model
#from src.models.evaluate import evaluate_model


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





if __name__ == "__main__":
    main()