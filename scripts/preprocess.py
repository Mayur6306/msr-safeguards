"""Build the English GitSkills dataset. Run from the project root."""

import os

import duckdb
import fasttext

repo_id = "mvaccargiu/gitskills"
revision = "ebab17454a7c236f8f26b183567f1a126f42e3f8"
source = f"hf://datasets/{repo_id}@{revision}/data"

# Load fastText to identify the language of each skill.
model = fasttext.load_model("data/models/lid.176.ftz")


def english_score(content):
    if content is None:
        return None

    # Normalize only the text sent to fastText.
    text = " ".join(content.lstrip("\ufeff").split())
    labels, scores = model.predict([text], k=1)

    if labels[0] and labels[0][0] == "__label__en":
        return float(scores[0][0])

    return None


# Open the preprocessing database and enable reads from Hugging Face.
con = duckdb.connect("data/preprocessing.duckdb", config={"threads": 4})
con.execute("INSTALL httpfs")
con.execute("LOAD httpfs")

# Read whole shards for the full dataset scan.
con.execute("SET http_timeout = 120")
con.execute("SET force_download = true")

# Make the fastText language score available in DuckDB queries.
con.create_function(
    "english_score",
    english_score,
    ["VARCHAR"],
    "DOUBLE",
    null_handling="special",
)

# Load the needed columns from all 31 artifact shards.
shards = [f"{source}/artifacts/part-{part:05d}.parquet" for part in range(31)]

con.execute("""
    CREATE OR REPLACE TABLE artifacts AS
    SELECT file_sha, repo_full_name, path, filename, location_class,
           discovered_at, dedup_primary, content_fetched, content_sha_ok,
           name, description, content, composition_fetched,
           composition_truncated, has_scripts, has_references,
           sibling_count, sibling_bytes
    FROM read_parquet(?)
""", [shards])

print("Dataset loaded.")

# Count total occurrences and distinct repositories for each skill hash.
con.execute("""
    CREATE OR REPLACE TABLE reuse AS
    SELECT file_sha, count(*) AS occurrence_count,
           count(DISTINCT repo_full_name) AS repository_count,
           count_if(dedup_primary = 1) AS representative_count
    FROM artifacts
    GROUP BY file_sha
""")

source_rows, invalid_hashes = con.execute("""
    SELECT sum(occurrence_count),
           count_if(file_sha IS NULL OR representative_count <> 1)
    FROM reuse
""").fetchone()
if invalid_hashes:
    raise ValueError("Every skill hash must have exactly one representative row.")

# Check only representative rows for missing, empty, or invalid text.
# Hash status 1 is a match and 2 is a source repair.
con.execute("""
    CREATE OR REPLACE TABLE text_checks AS
    SELECT file_sha, CASE
        WHEN content IS NULL THEN 'missing'
        WHEN trim(content) = '' THEN 'empty'
        WHEN coalesce(content_sha_ok, 0) NOT IN (1, 2)
             OR contains(content, chr(0)) THEN 'invalid'
        ELSE 'ready'
    END AS text_status
    FROM artifacts
    WHERE dedup_primary = 1
""")

# Score valid representative text with fastText.
con.execute("""
    CREATE OR REPLACE TABLE language_scores AS
    SELECT a.file_sha, english_score(a.content) AS language_score
    FROM artifacts a
    JOIN text_checks t USING (file_sha)
    WHERE a.dedup_primary = 1 AND t.text_status = 'ready'
""")

# Keep skills whose top language is English and whose score is at least 0.60.
con.execute("""
    CREATE OR REPLACE VIEW eligible AS
    SELECT *
    FROM language_scores
    WHERE language_score >= 0.60
""")

print("Language filtering complete.")

# Keep every occurrence and attach repository metadata when available.
con.execute("""
    CREATE OR REPLACE TABLE occurrences AS
    SELECT a.* EXCLUDE (content, name, description),
           r.full_name IS NOT NULL AS repo_metadata_matched,
           r.metadata_fetched AS repo_metadata_fetched, r.stars AS repo_stars,
           r.forks AS repo_forks, r.language AS repo_language, r.license AS repo_license,
           r.is_fork AS repo_is_fork, r.created_at AS repo_created_at,
           r.pushed_at AS repo_pushed_at
    FROM artifacts a
    LEFT JOIN read_parquet(?) r ON a.repo_full_name = r.full_name
""", [f"{source}/repos/part-00000.parquet"])

if con.execute("SELECT count(*) FROM occurrences").fetchone()[0] != source_rows:
    raise ValueError("The repository metadata join changed the occurrence count.")

# Build one row per eligible hash with its original text and reuse counts.
con.execute("""
    CREATE OR REPLACE VIEW skills AS
    SELECT a.* EXCLUDE (dedup_primary, discovered_at), e.language_score,
           u.occurrence_count, u.repository_count
    FROM artifacts a
    JOIN eligible e USING (file_sha)
    JOIN reuse u USING (file_sha)
    WHERE a.dedup_primary = 1
""")

# Count how many records remain after each filtering step.
con.execute("""
    CREATE OR REPLACE TABLE filtering_counts AS
    WITH counts AS (
        SELECT count(*) AS total, count_if(text_status = 'missing') AS missing,
               count_if(text_status = 'empty') AS empty,
               count_if(text_status = 'invalid') AS invalid
        FROM text_checks
    )
    SELECT 0 AS step, 'input_occurrences' AS stage, sum(occurrence_count)::BIGINT AS remaining
    FROM reuse
    UNION ALL SELECT 1, 'dedup_primary', total FROM counts
    UNION ALL SELECT 2, 'non_missing', total - missing FROM counts
    UNION ALL SELECT 3, 'non_empty', total - missing - empty FROM counts
    UNION ALL SELECT 4, 'valid_content', total - missing - empty - invalid FROM counts
    UNION ALL SELECT 5, 'english_at_0.60', count(*) FROM eligible
""")

# Write both Parquet datasets and the filtering counts CSV.
os.makedirs("data/preprocessed", exist_ok=True)

con.execute("""
    COPY skills TO 'data/preprocessed/skills.parquet'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

con.execute("""
    COPY occurrences TO 'data/preprocessed/occurrences.parquet'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

con.execute("""
    COPY (SELECT * FROM filtering_counts ORDER BY step)
    TO 'data/preprocessed/filtering_counts.csv'
    (FORMAT CSV, HEADER)
""")

print("Preprocessing complete.")

con.close()
