"""
================================================================================
Phase 4 — Lean Preprocessing Pipeline (OCR-Realistic Features Only)
Food Product Health Score Prediction (Nutri-Score)
================================================================================
Features used:
  • 8  nutrition values   (from the nutrition facts label)
  • 5  binary signals     (derived from ingredients text)
  • 50 TF-IDF features    (from ingredients text, capped low)
  ─────────────────────────────────────────────────────
  Total: ~63 features  (+ target)
================================================================================
"""

import re
import warnings
import joblib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings("ignore")

print("=" * 70)
print("  PHASE 4 — Lean Preprocessing Pipeline (Nutrition Label Only)")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

INPUT_CSV        = "preprocessedPhase3FoodFacts.csv"
OUTPUT_CSV       = "phase4_final_dataset.csv"
MODEL_PATH       = "phase4_xgb_model.joblib"
SCALER_PATH      = "phase4_scaler.joblib"
VECTORIZER_PATH  = "phase4_tfidf_vectorizer.joblib"

TFIDF_MAX_FEATURES = 50   # deliberately small — keeps total columns ~63
RANDOM_STATE       = 42

NUTRITION_COLS = [
    "energy_kcal_100g",
    "fat_100g",
    "saturated_fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
]

# Nutri-Score label mapping
TARGET_COL    = "nutriscore_letter"
SCORE_TO_INT  = {1.0: 0, 2.0: 1, 3.0: 2, 4.0: 3, 5.0: 4}
INT_TO_LABEL  = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────────────────────────────────────

print("\n[1/6] Loading dataset...")
df = pd.read_csv(INPUT_CSV, low_memory=False)
print(f"  Loaded: {len(df):,} rows × {len(df.columns)} columns")


# ─────────────────────────────────────────────────────────────────────────────
# 2. SELECT ONLY OCR-REALISTIC COLUMNS
# ─────────────────────────────────────────────────────────────────────────────

print("\n[2/6] Selecting OCR-realistic features only...")

KEEP_COLS = NUTRITION_COLS + ["ingredients_text_cleaned", TARGET_COL]
df = df[[c for c in KEEP_COLS if c in df.columns]].copy()

# Drop rows missing the target
n_before = len(df)
df = df[df[TARGET_COL].notna()]
print(f"  Dropped {n_before - len(df)} rows with missing Nutri-Score")

# Drop rows missing ANY critical nutrition value
# (a nutrition label without these isn't usable)
critical = ["energy_kcal_100g", "fat_100g", "carbohydrates_100g",
            "sugars_100g", "proteins_100g"]
n_before = len(df)
df = df.dropna(subset=critical)
print(f"  Dropped {n_before - len(df)} rows with missing critical nutrition")
print(f"  Remaining: {len(df):,} rows, {len(df.columns)} columns")

# Impute remaining optional nutrients with column median
for col in ["saturated_fat_100g", "fiber_100g", "salt_100g"]:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())


# ─────────────────────────────────────────────────────────────────────────────
# 3. TARGET VARIABLE
# ─────────────────────────────────────────────────────────────────────────────

print("\n[3/6] Preparing target variable...")

df["nutriscore_class"] = df[TARGET_COL].map(SCORE_TO_INT)
df = df[df["nutriscore_class"].notna()]   # drop any unmappable values
df["nutriscore_class"] = df["nutriscore_class"].astype(int)

dist = df["nutriscore_class"].map(INT_TO_LABEL).value_counts().sort_index()
print("  Class distribution:")
for grade, cnt in dist.items():
    bar = "█" * (cnt // 60)
    print(f"    {grade} : {cnt:5d}  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. BINARY INGREDIENT FEATURES
# ─────────────────────────────────────────────────────────────────────────────

print("\n[4/6] Engineering binary ingredient features...")

ing = df["ingredients_text_cleaned"].fillna("").astype(str).str.lower()

# Additive count (E-numbers on the label)
df["additives_count"] = ing.apply(
    lambda t: len(re.findall(r"\be\d{3,4}[a-z]?\b", t))
)

# Common sugar synonyms (multi-language)
SUGAR_KWS = [
    "sugar", "sucre", "azúcar", "zucker", "zucchero",
    "glucose", "glucosa", "fructose", "dextrose", "sucrose",
    "sirop", "syrup", "jarabe", "sciroppo", "honey", "miel",
    "molasses", "agave",
]
df["has_sugar"] = ing.apply(
    lambda t: int(any(kw in t for kw in SUGAR_KWS))
)

# Syrups and liquid sugars
SYRUP_KWS = ["syrup", "sirop", "jarabe", "sciroppo", "high fructose"]
df["has_syrup"] = ing.apply(
    lambda t: int(any(kw in t for kw in SYRUP_KWS))
)

# Palm oil (environmental + health signal)
PALM_KWS = ["palm", "palmitate", "palmate"]
df["has_palm_oil"] = ing.apply(
    lambda t: int(any(kw in t for kw in PALM_KWS))
)

# Artificial colourants (bad additives, common E-numbers)
COLOUR_KWS = [
    "e110", "e102", "e129", "e133", "e151", "e104", "e122",
    "artificial color", "artificial colour",
]
df["has_artificial_color"] = ing.apply(
    lambda t: int(any(kw in t for kw in COLOUR_KWS))
)

BINARY_COLS = [
    "additives_count",
    "has_sugar",
    "has_syrup",
    "has_palm_oil",
    "has_artificial_color",
]
print(f"  Created {len(BINARY_COLS)} binary/count ingredient features")


# ─────────────────────────────────────────────────────────────────────────────
# 5. TF-IDF ON INGREDIENTS (capped at 50 features)
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n[5/6] TF-IDF on ingredients (max {TFIDF_MAX_FEATURES} features)...")

vectorizer = TfidfVectorizer(
    max_features  = TFIDF_MAX_FEATURES,
    ngram_range   = (1, 2),     # unigrams + bigrams ("palm oil", "corn syrup")
    sublinear_tf  = True,       # log(1+tf) — reduces term-frequency dominance
    min_df        = 5,          # ignore ingredients appearing in <5 products
    max_df        = 0.95,       # ignore near-universal tokens
    strip_accents = "unicode",  # handle accented multilingual text
    token_pattern = r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{1,}\b",
)

corpus = ing.tolist()
tfidf_matrix = vectorizer.fit_transform(corpus)
tfidf_cols   = [f"tfidf_{t}" for t in vectorizer.get_feature_names_out()]
tfidf_df     = pd.DataFrame(
    tfidf_matrix.toarray(), columns=tfidf_cols, index=df.index
)

print(f"  TF-IDF features: {len(tfidf_cols)}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. ASSEMBLE FINAL FEATURE MATRIX
# ─────────────────────────────────────────────────────────────────────────────

print("\n[6/6] Assembling final dataset...")

feature_cols = NUTRITION_COLS + BINARY_COLS
X_tabular    = df[feature_cols].astype("float32")
X            = pd.concat(
    [X_tabular.reset_index(drop=True), tfidf_df.reset_index(drop=True)],
    axis=1,
)
y = df["nutriscore_class"].reset_index(drop=True)

print(f"  Feature matrix : {X.shape[0]:,} rows × {X.shape[1]} columns")
print(f"    ├─ nutrition : {len(NUTRITION_COLS)}")
print(f"    ├─ binary    : {len(BINARY_COLS)}")
print(f"    └─ TF-IDF   : {len(tfidf_cols)}")
print(f"  Target         : {y.nunique()} classes (A–E)")

# Save clean dataset
out = pd.concat([X, y.rename("nutriscore_class")], axis=1)
out["nutriscore_label"] = y.map(INT_TO_LABEL)
out.to_csv(OUTPUT_CSV, index=False)
print(f"\n  Saved → {OUTPUT_CSV}  ({out.shape})")


# ─────────────────────────────────────────────────────────────────────────────
# BONUS: TRAIN + EVALUATE (XGBoost baseline)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 70)
print("  BONUS — XGBoost Baseline (on lean feature set)")
print("─" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Scale nutrition columns (TF-IDF is already in [0,1])
scaler = StandardScaler()
nutrition_idx = [X_train.columns.get_loc(c) for c in NUTRITION_COLS if c in X_train.columns]

X_train_arr = X_train.values.astype("float32")
X_test_arr  = X_test.values.astype("float32")

X_train_arr[:, nutrition_idx] = scaler.fit_transform(X_train_arr[:, nutrition_idx])
X_test_arr[:, nutrition_idx]  = scaler.transform(X_test_arr[:, nutrition_idx])

# Train XGBoost
model = xgb.XGBClassifier(
    n_estimators      = 300,
    max_depth         = 5,
    learning_rate     = 0.1,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    use_label_encoder = False,
    eval_metric       = "mlogloss",
    random_state      = RANDOM_STATE,
    n_jobs            = -1,
)

model.fit(
    X_train_arr, y_train,
    eval_set=[(X_test_arr, y_test)],
    verbose=False,
)

# Evaluate
y_pred = model.predict(X_test_arr)
acc    = accuracy_score(y_test, y_pred)
labels = [INT_TO_LABEL[i] for i in sorted(y.unique())]

print(f"\n  Test Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=labels))

print("  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
header = "       " + "  ".join(f"{l:>3}" for l in labels)
print(f"  {header}")
for i, row in enumerate(cm):
    row_str = "  ".join(f"{v:>3}" for v in row)
    print(f"  {labels[i]:>5}  {row_str}")

# Save artifacts
joblib.dump(model,      MODEL_PATH)
joblib.dump(scaler,     SCALER_PATH)
joblib.dump(vectorizer, VECTORIZER_PATH)
print(f"\n  Saved model     → {MODEL_PATH}")
print(f"  Saved scaler    → {SCALER_PATH}")
print(f"  Saved vectorizer→ {VECTORIZER_PATH}")

print("\n" + "=" * 70)
print("  Pipeline complete.")
print("=" * 70)
