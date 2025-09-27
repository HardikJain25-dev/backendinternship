import pandas as pd

def safe_rename(df, rename_map):
    """Rename columns only if they exist"""
    return df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

# Load Dataset A
dataset_a = pd.read_csv("data/dataset_a.csv")
print("Dataset A columns:", dataset_a.columns.tolist())
dataset_a = safe_rename(dataset_a, {
    "Internship Title": "title",
    "Location": "location",
    "Stipend": "stipend",
    "Duration": "duration"
})
if "title" not in dataset_a.columns:
    dataset_a["title"] = "unknown"
if "skills" not in dataset_a.columns:
    dataset_a["skills"] = "unknown"
if "sector" not in dataset_a.columns:
    dataset_a["sector"] = "unknown"

# Load Dataset B
dataset_b = pd.read_csv("data/dataset_b.csv")
print("Dataset B columns:", dataset_b.columns.tolist())
dataset_b = safe_rename(dataset_b, {
    "Title": "title",
    "Skills": "skills",
    "Location": "location",
    "Perks": "stipend",
    "Duration": "duration"
})
if "title" not in dataset_b.columns:
    dataset_b["title"] = "unknown"
if "skills" not in dataset_b.columns:
    dataset_b["skills"] = "unknown"
if "sector" not in dataset_b.columns:
    dataset_b["sector"] = "unknown"

# Standardize text safely
for df in [dataset_a, dataset_b]:
    for col in ["title", "skills", "location", "stipend", "duration"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower()

# Combine datasets
combined = pd.concat([dataset_a, dataset_b], ignore_index=True)

# Drop duplicates
combined.drop_duplicates(subset=["title", "location"], inplace=True)

# Save
combined.to_csv("data/internships_combined.csv", index=False)

print("✅ Combined dataset saved as data/internships_combined.csv")
print(f"Total rows: {len(combined)}")
