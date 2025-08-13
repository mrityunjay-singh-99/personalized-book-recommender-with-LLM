import pandas as pd
from sklearn.preprocessing import MinMaxScaler

TARGET_COLUMNS = [
    'User-ID', 'ISBN', 'Book-Title', 'Book-Author', 'Year-Of-Publication',
    'Publisher', 'Location', 'Book-Rating', 'Age',
    'Image-URL-S', 'Image-URL-M', 'Image-URL-L'
]

def preprocess_books_data(file_path: str, output_file: str) -> str:
    # Load the data
    df = pd.read_csv(file_path, encoding="utf-8", low_memory=False)

    # Select only the target columns
    df = df[[col for col in TARGET_COLUMNS if col in df.columns]]

    # Check if the DataFrame is empty
    if df.empty:
        raise ValueError("The DataFrame is empty. Please check the input data.")

    # Remove duplicates
    df.drop_duplicates(inplace=True)

    # Fill missing values
    df['Book-Title'] = df['Book-Title'].fillna("Unknown Title")
    df['Book-Author'] = df['Book-Author'].fillna("Unknown Author")
    df['Year-Of-Publication'] = pd.to_numeric(df['Year-Of-Publication'], errors='coerce')
    df['Year-Of-Publication'] = df['Year-Of-Publication'].fillna(0).astype(int)
    df['Publisher'] = df['Publisher'].fillna("Unknown Publisher")
    df['Location'] = df['Location'].fillna("Unknown Location")
    df['Book-Rating'] = df['Book-Rating'].fillna(0)
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Image-URL-S'] = df['Image-URL-S'].fillna("")
    df['Image-URL-M'] = df['Image-URL-M'].fillna("")
    df['Image-URL-L'] = df['Image-URL-L'].fillna("")

    # Filter data
    current_year = pd.Timestamp.now().year
    df = df[(df['Year-Of-Publication'] >= 1450) & (df['Year-Of-Publication'] <= current_year)]
    df = df[(df['Book-Rating'] >= 0) & (df['Book-Rating'] <= 10)]

    # Normalize Age
    scaler = MinMaxScaler()
    df[['Age']] = scaler.fit_transform(df[['Age']])

    # Save the processed data
    df.reset_index(drop=True, inplace=True)
    df.to_csv(output_file, index=False, encoding="utf-8")

    print(f"✅ Preprocessing complete. Saved to: {output_file}")
    print(f"📊 Final dataset shape: {df.shape}")

    return output_file
