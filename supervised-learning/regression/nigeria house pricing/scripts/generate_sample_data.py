from pathlib import Path
import numpy as np
import pandas as pd

def generate(path: str = "data/raw/house_rent.csv", rows: int = 1200, seed: int = 42):
    rng = np.random.default_rng(seed)
    cities = {
        "Lagos": ["Lekki", "Ikeja", "Yaba", "Surulere", "Ajah"],
        "Abuja": ["Wuse", "Gwarinpa", "Maitama", "Kubwa"],
        "Ibadan": ["Bodija", "UI", "Akobo", "Ring Road"],
        "Port Harcourt": ["GRA", "Rumuola", "Peter Odili"],
    }
    city_base = {"Lagos": 1.8e6, "Abuja": 1.5e6, "Ibadan": 650000, "Port Harcourt": 950000}
    property_types = ["Apartment", "Duplex", "Detached house", "Bungalow"]
    furnishing = ["Unfurnished", "Semi-furnished", "Furnished"]
    records = []
    for _ in range(rows):
        city = rng.choice(list(cities))
        neighborhood = rng.choice(cities[city])
        ptype = rng.choice(property_types, p=[.48, .18, .20, .14])
        bedrooms = int(rng.integers(1, 6))
        bathrooms = int(max(1, bedrooms + rng.integers(0, 3)))
        area = float(np.clip(rng.normal(65 + bedrooms * 35, 22), 25, 450))
        age = int(rng.integers(0, 35))
        furnished = rng.choice(furnishing, p=[.55, .25, .20])
        parking = int(rng.choice([0, 1], p=[.3, .7]))
        neighborhood_factor = 1.0 + (sum(map(ord, neighborhood)) % 30) / 100
        type_factor = {"Apartment": 1.0, "Duplex": 1.55, "Detached house": 1.7, "Bungalow": 1.1}[ptype]
        furnishing_factor = {"Unfurnished": 1.0, "Semi-furnished": 1.12, "Furnished": 1.28}[furnished]
        rent = (city_base[city] * .35 + bedrooms * 180000 + area * 6500) * neighborhood_factor * type_factor * furnishing_factor
        rent *= (1 + parking * .06) * (1 - min(age, 30) * .004)
        rent *= rng.normal(1, .13)
        records.append({
            "city": city, "neighborhood": neighborhood, "property_type": ptype,
            "bedrooms": bedrooms, "bathrooms": bathrooms, "area_sqm": round(area, 1),
            "furnishing": furnished, "has_parking": parking, "property_age": age,
            "monthly_rent_ngn": round(max(80000, rent), 2),
        })
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output, index=False)
    print(f"Wrote {rows} synthetic rows to {output}")

if __name__ == "__main__":
    generate()
