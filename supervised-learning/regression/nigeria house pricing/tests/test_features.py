from src.features.feature_engineering import create_features

def test_feature_builder_keeps_expected_columns():
    import pandas as pd
    row = {
        "city":"Lagos", "neighborhood":"Lekki", "property_type":"Apartment",
        "bedrooms":2, "bathrooms":2, "area_sqm":100, "furnishing":"Unfurnished",
        "has_parking":1, "property_age":5, "monthly_rent_ngn":1500000
    }
    result = create_features(pd.DataFrame([row]))
    assert "monthly_rent_ngn" not in result.columns
    assert len(result.columns) == 9
