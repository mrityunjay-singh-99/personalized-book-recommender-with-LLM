import os
import pandas as pd

def detect_csv_by_columns(folder_path, required_cols):
    required_lower = {col.lower() for col in required_cols}
    for file in os.listdir(folder_path):
        if file.lower().endswith(".csv"):
            file_path = os.path.join(folder_path, file)
            try:
                df = pd.read_csv(file_path, nrows=5, encoding="latin-1")
                df_cols_lower = {col.lower() for col in df.columns}
                if required_lower.issubset(df_cols_lower):
                    return file_path
            except Exception as e:
                print(f"⚠️ Skipping {file}: {e}")
    return None

def safe_read_csv(path, usecols=None):
    try:
        return pd.read_csv(path, encoding="utf-8", usecols=usecols)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", usecols=usecols)

def load_and_merge_data(data_dir, output_file="processed_books_data.csv"):
    books_path = detect_csv_by_columns(data_dir, 
        ['ISBN', 'Book-Title', 'Book-Author', 'Year-Of-Publication', 'Publisher'])
    ratings_path = detect_csv_by_columns(data_dir, ['User-ID', 'ISBN', 'Book-Rating'])
    users_path = detect_csv_by_columns(data_dir, ['User-ID', 'Location', 'Age'])

    if not all([books_path, ratings_path, users_path]):
        raise FileNotFoundError("❌ Missing required CSV files in folder.")

    print(f"📂 Books file: {books_path}")
    print(f"📂 Ratings file: {ratings_path}")
    print(f"📂 Users file: {users_path}")

    books_df = safe_read_csv(books_path, 
        usecols=['ISBN', 'Book-Title', 'Book-Author', 'Year-Of-Publication', 
                 'Publisher', 'Image-URL-S', 'Image-URL-M', 'Image-URL-L']).drop_duplicates(subset=["ISBN"])
    
    ratings_df = safe_read_csv(ratings_path, usecols=['User-ID', 'ISBN', 'Book-Rating'])
    users_df = safe_read_csv(users_path, usecols=['User-ID', 'Location', 'Age']).drop_duplicates(subset=["User-ID"])

    merged_df = ratings_df.merge(books_df, on="ISBN", how="inner") \
                          .merge(users_df, on="User-ID", how="inner")

    col_order = [
        'User-ID', 'ISBN', 'Book-Title', 'Book-Author', 'Year-Of-Publication',
        'Publisher', 'Location', 'Book-Rating', 'Age', 'Image-URL-S', 'Image-URL-M', 'Image-URL-L'
    ]
    merged_df = merged_df[[col for col in col_order if col in merged_df.columns]]

    output_path = os.path.join(data_dir, output_file)
    merged_df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"✅ Saved merged file: {output_path}")
    print(f"📊 Dataset shape: {merged_df.shape}")
    return output_path  
