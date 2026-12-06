import pandas as pd
import pytest
from src.data.cleaning import clean_data
from src.data.validation import validate_data

def sample_frame():
    return pd.DataFrame([{
        "city":"Lagos", "neighborhood":"Lekki", "property_type":"Apartment",
        "bedrooms":2, "bathrooms":2, "area_sqm":100, "furnishing":"Unfurnished",
        "has_parking":1, "property_age":5, "monthly_rent_ngn":1500000
    }])

def test_cleaning_removes_duplicates():
    frame = pd.concat([sample_frame(), sample_frame()], ignore_index=True)
    assert len(clean_data(frame)) == 1

def test_validation_accepts_valid_data():
    validate_data(sample_frame())

def test_validation_rejects_non_positive_rent():
    frame = sample_frame()
    frame.loc[0, "monthly_rent_ngn"] = 0
    with pytest.raises(ValueError):
        validate_data(frame)
