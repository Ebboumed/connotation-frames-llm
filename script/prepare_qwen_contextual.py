
import pandas as pd
from pathlib import Path

INPUT = Path("data/annotations/agnews_sentence_annotation_Mohamed.xlsx")
OUTPUT = Path("data/processed/qwen_contextual_input.csv")

df = pd.read_excel(INPUT, sheet_name="Sentence labeling").fillna("")

def get_participant(row, suggested, corrected):
    correction = str(row[corrected]).strip()
    if correction:
        return correction
    return str(row[suggested]).strip()

results = []

for _, row in df.iterrows():
    x = get_participant(
        row, "Suggested X (actor)", "Corrected X"
    )
    y = get_participant(
        row, "Suggested Y (target)", "Corrected Y"
    )

    results.append({
        "item_id": str(row["Item ID"]).strip(),
        "verb": str(row["Verb"]).strip(),
        "dimension": str(row["Dimension"]).strip(),
        "sentence": str(row["Original AG News text"]).strip(),
        "x": x,
        "y": y,
        "roles_flag": str(row["X/Y roles correct?"]).strip()
    })

output_df = pd.DataFrame(results)

if output_df["item_id"].duplicated().any():
    raise ValueError("Duplicate Item IDs found")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
output_df.to_csv(OUTPUT, index=False)

print("Total sentences:", len(output_df))
print("\nDimensions:")
print(output_df["dimension"].value_counts())

print("\nMissing X:", output_df["x"].eq("").sum())
print("Missing Y:", output_df["y"].eq("").sum())

print("\nFirst 5 examples:")
print(output_df.head().to_string(index=False))

print("\nSaved to:", OUTPUT)

