
import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.cluster import MiniBatchKMeans

INPUT = Path("data/processed/agnews_prepared.csv")
OUTPUT = Path("data/processed/agnews_diverse_sample.csv")

SAMPLES_PER_VERB = 20
RANDOM_SEED = 42

# Load prepared AG News sentences
df = pd.read_csv(INPUT).fillna("")

print("Total prepared sentences:", len(df))

# Use the embedding model we already installed
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

selected_rows = []

for verb, group in df.groupby("verb"):

    group = group.copy().reset_index(drop=True)

    # Prefer sentences with clear grammatical roles,
    # but keep other sentences eligible.
    group["quality_priority"] = (
        group["has_subject_object"]
        .astype(str)
        .str.lower()
        .eq("true")
        .astype(int)
    )

    sentences = group["clean_sentence"].tolist()

    print(f"Processing {verb}: {len(sentences)} sentences")

    # Generate sentence embeddings
    embeddings = model.encode(
        sentences,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    n_clusters = min(SAMPLES_PER_VERB, len(sentences))

    if n_clusters == 1:
        group["cluster"] = 0
        selected_rows.append(group.iloc[0])
        continue

    clustering = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_SEED,
        batch_size=256,
        n_init=3
    )

    group["cluster"] = clustering.fit_predict(embeddings)

    # Select one representative sentence from each cluster.
    for cluster_id in range(n_clusters):

        candidates = group[group["cluster"] == cluster_id]

        if candidates.empty:
            continue

        candidate_indices = candidates.index.to_numpy()

        centroid = clustering.cluster_centers_[cluster_id]

        # Similarity to cluster center
        scores = embeddings[candidate_indices] @ centroid

        # Prefer clear roles without completely
        # ignoring semantic representativeness.
        quality_bonus = (
            candidates["quality_priority"].to_numpy() * 0.10
        )

        combined_scores = scores + quality_bonus

        best_local_index = np.argmax(combined_scores)
        best_index = candidate_indices[best_local_index]

        selected_rows.append(group.loc[best_index])

sample = pd.DataFrame(selected_rows)

sample = sample.drop_duplicates(
    subset=["verb", "clean_sentence"]
)

# Add manual review columns
sample["target_participant"] = ""
sample["dimension"] = ""
sample["provisional_label"] = ""
sample["review_status"] = ""
sample["notes"] = ""

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
sample.to_csv(OUTPUT, index=False)

print("\nSelected sentences:", len(sample))

print("\nSentences per verb:")
print(sample["verb"].value_counts())

print("\nSaved to:", OUTPUT)

