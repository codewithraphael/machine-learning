from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, KFold, cross_val_score
from sklearn.metrics import accuracy_score, r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error

from config import RANDOM_STATE

def evaluate_models(name, pipe, x_train, y_train, x_test, y_test):

    y_pred = pipe.predict(x_test)
    train_score = pipe.score(x_train, y_train)
    accuracy = accuracy_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv = cross_val_score(pipe, x_train, y_train, cv = kf, scoring='r2')


    print('='*100)
    print({name})
    print('='*100)

    print(f'\n ==== TRAIN SCORE ==== \n {train_score:.2f}')
    print(f'\n ==== ACCURACY ==== \n {accuracy:.3f}')
    print(f'\n ==== COEFFICIENT OF DETERMINATION (R2) ==== \n {r2:.3f}')
    print(f'\n ==== MEAN ABSOLUTE ERROR ==== \n {mae:.3f}')
    print(f'\n ==== MEAN SQUARED ERROR ==== \n {mse:.3f}')
    print(f'\n ==== ROOT MEAN SQUARED ERROR ==== \n {rmse:.3f}')
    print(f'\n ==== CROSS VALIDATION SCORE ==== \n {cv.mean():3f} (+/-) {cv.std():3f}')


    return {
        'TRAIN SCORE': train_score,
        'ACCURACY': accuracy,
        'R2': r2,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'CV MEAN': cv.mean(),
        'CV STD': cv.std()
    }