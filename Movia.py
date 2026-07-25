import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_data(filepath='movies.csv'):
    # Load dataset
    df = pd.read_csv(filepath)
    
    # Preprocess genres: replace pipe separator '|' with space for vectorization
    df['clean_features'] = df['genres'].str.replace('|', ' ', regex=False) + " " + df['title']
    return df

def get_movie_recommendations(user_query, df, top_n=5):
    # Initialize TF-IDF Vectorizer
    tfidf = TfidfVectorizer(stop_words='english')
    
    # Transform movie features and user input into numerical vectors
    tfidf_matrix = tfidf.fit_transform(df['clean_features'])
    user_vec = tfidf.transform([user_query])
    
    # Compute similarity between user query and all movies
    similarity_scores = cosine_similarity(user_vec, tfidf_matrix).flatten()
    
    # Get top matching indices
    df['match_score'] = similarity_scores
    recommendations = df[df['match_score'] > 0].sort_values(by='match_score', ascending=False)
    
    return recommendations.head(top_n)

def run_recommender():
    print("=" * 55)
    print("      🎬 NELSONAI RECOMMENDATION ENGINE 🎬      ")
    print("=" * 55)
    
    df = load_data('movies.csv')
    print(f"Loaded {len(df):,} movies successfully!\n")
    print("Type genres, titles, or themes (e.g., 'Animation Comedy', 'Action Space', 'Toy Story').")
    print("Type 'exit' to quit.\n")
    
    while True:
        user_input = input("Enter your preferences: ").strip()
        
        if user_input.lower() in ['exit', 'quit']:
            print("Goodbye! Enjoy your movies!")
            break
            
        if not user_input:
            print("Please enter a valid preference or keyword.\n")
            continue
            
        results = get_movie_recommendations(user_input, df, top_n=5)
        
        print(f"\n--- Top Recommendations for '{user_input}' ---")
        if results.empty:
            print("No matching movies found. Try different genres or keywords!\n")
        else:
            for idx, row in results.iterrows():
                score_pct = row['match_score'] * 100
                print(f"• {row['title']} (ID: {row['movieId']}) — Match Score: {score_pct:.1f}%")
                print(f"  Genres: {row['genres']}")
            print("\n")

if __name__ == "__main__":
    run_recommender()