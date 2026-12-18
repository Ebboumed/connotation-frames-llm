import pandas as pd
from pathlib import Path

# Paths
input_file = Path("data/raw/full_frame_info.txt")
output_file = Path("data/processed/effect_o_all.csv")

# Read original Rashkin dataset
df = pd.read_csv(input_file, sep="\t")

print(f"Number of verbs in original file: {len(df)}")
print(f"Columns: {list(df.columns)}")

# Keep only what we need for this first experiment
effect = df[["verb", "Effect(o)"]].copy()

effect = effect.rename(columns={
    "Effect(o)": "human_score"
})

# Convert Rashkin's numerical scores to the three labels
def get_label(score):
    if score < -0.25:
        return "Negative"
    elif score > 0.25:
        return "Positive"
    else:
        return "Neutral"

effect["human_label"] = effect["human_score"].apply(get_label)

# Save
output_file.parent.mkdir(parents=True, exist_ok=True)
effect.to_csv(output_file, index=False)

# Show distribution
print("\nGold-label distribution:")
print(effect["human_label"].value_counts())

print("\nGold-label percentages:")
print(
    (effect["human_label"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nFirst 10 rows:")
print(effect.head(10))

print(f"\nSaved to: {output_file}")
