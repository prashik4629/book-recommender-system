import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# Load datasets
books = pd.read_csv('data/BX-Books.csv', sep=';', encoding='latin-1', on_bad_lines='skip')
users = pd.read_csv('data/BX-Users.csv', sep=';', encoding='latin-1', on_bad_lines='skip')
ratings = pd.read_csv('data/BX-Book-Ratings.csv', sep=';', encoding='latin-1', on_bad_lines='skip')

# Rename columns
books = books.rename(columns={
    "Book-Title": "title",
    "Book-Author": "author",
    "Year-Of-Publication": "year",
    "Image-URL-L": "img_url"
})

# Keep useful columns
books = books[['ISBN','title','author','year','Publisher','img_url']]

# Merge ratings with books
ratings_with_books = ratings.merge(books, on='ISBN')

# -----------------------------
# Popular Books Model
# -----------------------------

num_rating_df = ratings_with_books.groupby('title').count()['Book-Rating'].reset_index()
num_rating_df.rename(columns={'Book-Rating':'num_ratings'}, inplace=True)

avg_rating_df = ratings_with_books.groupby('title').mean(numeric_only=True)['Book-Rating'].reset_index()
avg_rating_df.rename(columns={'Book-Rating':'avg_rating'}, inplace=True)

popular_df = num_rating_df.merge(avg_rating_df, on='title')

popular_df = popular_df[popular_df['num_ratings'] >= 250].sort_values(
    'avg_rating', ascending=False
)

popular_df = popular_df.merge(books, on='title').drop_duplicates('title')

popular_df = popular_df[['title','author','img_url','num_ratings','avg_rating']]

# Save popular model
pickle.dump(popular_df, open('model/popular.pkl','wb'))

# -----------------------------
# Collaborative Filtering Model
# -----------------------------

# Users who rated more than 200 books
x = ratings_with_books.groupby('User-ID').count()['Book-Rating'] > 200
experienced_users = x[x].index

filtered_rating = ratings_with_books[
    ratings_with_books['User-ID'].isin(experienced_users)
]

# Books with at least 50 ratings
y = filtered_rating.groupby('title').count()['Book-Rating'] >= 50
famous_books = y[y].index

final_ratings = filtered_rating[
    filtered_rating['title'].isin(famous_books)
]

# Pivot table
pt = final_ratings.pivot_table(
    index='title',
    columns='User-ID',
    values='Book-Rating'
)

pt.fillna(0, inplace=True)

# Similarity matrix
similarity_scores = cosine_similarity(pt)

# Save models
pickle.dump(pt, open('model/books.pkl','wb'))
pickle.dump(similarity_scores, open('model/similarity.pkl','wb'))

print("✅ Model training complete")