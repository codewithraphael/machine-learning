from config import DATA_PATH, MODELS_PATH, PLOTS_PATH, RESULTS_PATH, CAT_COLUMNS, NUM_COLUMNS
from data_loader import load_data
from data_validation import validate_data
from eda import eda
from data_cleaning import clean_data
from preprocessing import feature_selection, preprocess_data
from train import train_model
from evaluation import evaluate_model, plot_model_comparison
from utils import save_model
from model_tuning import tune_model, evaluate_tuned_model

import warnings
warnings.filterwarnings("ignore")



def main():

    data = load_data(DATA_PATH)
    validate_data(data)
    eda(data)
    data = clean_data(data)
    X_train, X_test, y_train, y_test = feature_selection(data)
    transformer = preprocess_data()
    trained_models = train_model(transformer, X_train, y_train)

    evaluation_results = []
    for name, model in trained_models.items():
        evaluation_results.append(
            evaluate_model(name, model, X_train, X_test, y_train, y_test)
        )

    plot_model_comparison(trained_models, X_test, y_test)
    save_model(trained_models, name='XGBOOST CLASSIFIER')

    best_model, best_params = tune_model(trained_models, X_train, y_train, name='XGBOOST CLASSIFIER')
    evaluate_tuned_model(best_model, X_test, y_test, name='XGBOOST CLASSIFIER')
if __name__ == '__main__':
    main()