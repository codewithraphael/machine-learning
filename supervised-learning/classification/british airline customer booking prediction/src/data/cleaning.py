import pandas as pd
import numpy as np

def transform_outliers(data: pd.DataFrame) -> pd.DataFrame:

    ''' Applying Log transformation to normalize the data'''
    
    data['length_of_stay'] = np.log1p(data['length_of_stay'])
    data['purchase_lead'] = np.log1p(data['purchase_lead'])

    return data