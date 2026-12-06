from src.data.ingestion import load_data
from src.data.cleaning import clean_data
from src.data.validation import validate_data

if __name__ == "__main__":
    frame = clean_data(load_data("data/raw/house_rent.csv"))
    validate_data(frame)
    print(f"Data validation passed: {len(frame)} rows")
