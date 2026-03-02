import pandas as pd
import numpy as np
import random
from pathlib import Path
import json

def generate_mock_data():
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    communities = [
        "Downtown Dubai", "Dubai Marina", "Business Bay", "JVC", 
        "Palm Jumeirah", "DIFC", "Arabian Ranches"
    ]
    prop_types = ["Apartment", "Villa", "Townhouse", "Penthouse", "Studio"]

    # 1. Listings
    num_listings = 500
    listings = []
    for _ in range(num_listings):
        comm = random.choice(communities)
        ptype = random.choice(prop_types)
        beds = random.randint(1, 5) if ptype != "Studio" else 0
        baths = max(1, beds + random.randint(0, 1))
        sqft = random.randint(400, 800) if ptype == "Studio" else random.randint(800, 5000)
        base_price = sqft * random.uniform(800, 2500)
        
        listings.append({
            "community": comm,
            "property_type": ptype,
            "bedrooms": beds,
            "bathrooms": baths,
            "area_sqft": sqft,
            "listing_price": base_price,
            "build_year": random.randint(2010, 2024)
        })
    pd.DataFrame(listings).to_csv(raw_dir / "kaggle_listings.csv", index=False)

    # 2. Transactions
    transactions = []
    for _ in range(500):
        ptype = random.choice(prop_types)
        transactions.append({
            "community": random.choice(communities),
            "property_type": ptype,
            "bedrooms": random.randint(1, 5) if ptype != "Studio" else 0,
            "area_sqft": random.randint(500, 4000),
            "transaction_price": random.uniform(500000, 5000000),
            "transaction_year": random.choice([2022, 2023, 2024])
        })
    pd.DataFrame(transactions).to_csv(raw_dir / "transactions.csv", index=False)

    # 3. Rentals
    rentals = []
    for _ in range(500):
        ptype = random.choice(prop_types)
        rentals.append({
            "community": random.choice(communities),
            "property_type": ptype,
            "bedrooms": random.randint(1, 5) if ptype != "Studio" else 0,
            "annual_rent": random.uniform(50000, 300000)
        })
    pd.DataFrame(rentals).to_csv(raw_dir / "rentals.csv", index=False)
    
    # 4. Community map
    cmap = raw_dir / "community_mapping.json"
    with open(cmap, "w", encoding="utf-8") as f:
        json.dump({"_meta": "Mock mapping"}, f)
            
    print("Mock data generated strictly matching required schemas.")

if __name__ == "__main__":
    generate_mock_data()
