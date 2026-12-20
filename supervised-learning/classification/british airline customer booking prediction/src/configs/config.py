from pathlib import Path

BASE_DIR = Path(__file__).parents[2]
DATA_DIR = BASE_DIR / 'dataset' / 'raw' / 'customer_booking.csv'
MODEL_DIR = BASE_DIR / 'artifacts' / 'models'
PLOTS_DIR  = BASE_DIR / 'outputs' / 'plots'
MLRUNS_DIR = BASE_DIR / 'mlruns' / 'artifacts'

MODEL_DIR.mkdir(exist_ok=True, parents=True)
PLOTS_DIR.mkdir(exist_ok=True, parents=True)
MLRUNS_DIR.mkdir(exist_ok=True, parents=True)

CAT_COLS = [
    'sales_channel',
    'trip_type',
    'flight_day',
    'route',
    'booking_origin'
]

NUM_COLS = [
    'num_passengers',
    'purchase_lead',
    'length_of_stay',
    'flight_hour',
    'wants_extra_baggage',
    'wants_preferred_seat',
    'wants_in_flight_meals',
    'flight_duration'
]

TARGET_COL = 'booking_complete'

REQUIRED_COLS =[
    'sales_channel',
    'trip_type',
    'flight_day',
    'route',
    'booking_origin',
    'num_passengers',
    'purchase_lead',
    'length_of_stay',
    'flight_hour',
    'wants_extra_baggage',
    'wants_preferred_seat',
    'wants_in_flight_meals',
    'flight_duration',
    'booking_complete'
]

RANDOM_STATE = 42
TEST_SIZE = 0.25
THRESHOLD = 0.3