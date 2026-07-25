import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_FILE = 'dirty.csv'
OUTPUT_FILE = 'cleaned.csv'
# ==========================================

def clean_llm_dataset():
    print(f"--- Cleaning {INPUT_FILE} ---")
    
    # Load the dataset
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print(f"Error: Could not find {INPUT_FILE}. Make sure it is in the same folder.")
        return

    initial_count = len(df)
    print(f"Initial row count: {initial_count}")
    
    # 1. Remove rows where the 'body' is NaN (Null)
    # We only check the 'body' column because an email without a body is useless for training
    df_clean = df.dropna(subset=['body'])
    nulls_removed = initial_count - len(df_clean)
    print(f"Removed {nulls_removed} rows with missing text.")
    
    # 2. Remove exact duplicates based on the 'body' column
    # keep='first' ensures we retain at least one copy of the text
    df_clean = df_clean.drop_duplicates(subset=['body'], keep='first')
    duplicates_removed = (initial_count - nulls_removed) - len(df_clean)
    print(f"Removed {duplicates_removed} duplicate rows.")
    
    # Summary of the cleaned data
    final_count = len(df_clean)
    print(f"\nFinal row count: {final_count}")
    
    print("\nClass balance after cleaning:")
    print(df_clean['label'].value_counts())
    
    # Save the cleaned dataset
    df_clean.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
    print(f"\nSuccess! Cleaned dataset saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    clean_llm_dataset()
