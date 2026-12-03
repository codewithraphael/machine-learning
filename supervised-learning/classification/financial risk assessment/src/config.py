from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / 'data' / 'financial_risk_assessment.csv'
MODELS_PATH = PROJECT_ROOT / 'models'
PLOTS_PATH = PROJECT_ROOT / 'plots'
RESULTS_PATH = PROJECT_ROOT / 'evaluation_result'

DATA_PATH.mkdir(parents=True, exist_ok=True)
MODELS_PATH.mkdir(parents=True, exist_ok=True)
PLOTS_PATH.mkdir(parents=True, exist_ok=True)
RESULTS_PATH.mkdir(parents=True, exist_ok=True)

CAT_COLUMNS = [
    'gender',
    'education_level',
    'marital_status',
    'loan_purpose',
    'employment_status',
    'payment_history',
    'city',
    'state',
    'country'
]

NUM_COLUMNS = [
    'age',
    'income',
    'credit_score',
    'loan_amount',
    'years_at_current_job',
    'debt_to_income_ratio',
    'assets_value',
    'number_of_dependents',
    'previous_defaults',
    'marital_status_change'
]

REQUIRED_COLUMNS = [
    'Gender',
    'Education Level',
    'Marital Status',
    'Loan Purpose',
    'Employment Status',
    'Payment History',
    'City',
    'State',
    'Country',
    'Age',
    'Income',
    'Credit Score',
    'Loan Amount',
    'Years at Current Job',
    'Debt-to-Income Ratio',
    'Assets Value',
    'Number of Dependents',
    'Previous Defaults',
    'Marital Status Change',
    'Risk Rating'
]

TARGET_COLUMN = 'risk_rating'

RANDOM_STATE = 42