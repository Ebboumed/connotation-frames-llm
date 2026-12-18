
import pandas as pd
import re
import html
from pathlib import Path

INPUT = Path("data/processed/agnews_context_candidates.csv")
OUTPUT = Path("data/processed/agnews_prepared.csv")

df = pd.read_csv(INPUT).fillna("")

print("Original candidates:", len(df))

# Clean formatting without changing the original text
def clean_sentence(text):
    text = str(text)

    # Decode HTML entities
    text = html.unescape(text)

    # Common artifacts in AG News
    text = re.sub(r"#151;|&#151;", " - ", text)
    text = re.sub(r"#39;|&#39;", "'", text)
    text = re.sub(r"\bhellip;?\b", "...", text, flags=re.I)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text

df["original_sentence"] = df["sentence"]
df["clean_sentence"] = df["sentence"].apply(clean_sentence)

# Flag possible problems rather than deleting sentences
def quality_flags(row):
    text = row["clean_sentence"]
    flags = []

    if len(text) < 45:
        flags.append("short")

    if len(text) > 250:
        flags.append("long")

    if re.search(r"#\d+;|&[a-z]+;", text, re.I):
        flags.append("formatting_artifact")

    if not row["subject_candidate"]:
        flags.append("missing_subject")

    if not row["object_candidate"]:
        flags.append("missing_object")

    return ", ".join(flags) if flags else "none"

df["quality_flags"] = df.apply(quality_flags, axis=1)

# Flag sentences with both grammatical roles identified
df["has_subject_object"] = (
    df["subject_candidate"].str.strip().ne("") &
    df["object_candidate"].str.strip().ne("")
)

# Remove only exact duplicates
df = df.drop_duplicates(
    subset=["verb", "clean_sentence"]
).reset_index(drop=True)

# Preserve source information
df.to_csv(OUTPUT, index=False)

print("\nPrepared candidates:", len(df))

print("\nSentences per verb:")
print(df["verb"].value_counts())

print("\nQuality flags:")
print(df["quality_flags"].value_counts().head(15))

print("\nSentences with both subject and object:")
print(df["has_subject_object"].sum())

print("\nSaved to:", OUTPUT)

