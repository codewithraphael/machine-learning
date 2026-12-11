from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = BASE_DIR / 'artifacts' / 'models'
DATA_DIR = BASE_DIR / 'data' / 'raw' / 'customer_booking.csv'
PLOTS_DIR  = BASE_DIR / 'outputs' / 'plots'

MODEL_DIR.mkdir(exist_ok=True, parents=True)
DATA_DIR.mkdir(exist_ok=True, parents=True)
PLOTS_DIR.mkdir(exist_ok=True, parents=True)

CAT_COLS = [
    'sales_channel',
    'trip_types',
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
    'trip_types',
    'flight_day',
    'route',
    'booking_origin'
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
VAL_SIZE = 0.25