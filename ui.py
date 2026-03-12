import streamlit as st
import pickle
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

popular_df = pickle.load(open(os.path.join(BASE_DIR,"model/popular.pkl"),"rb"))
pt = pickle.load(open(os.path.join(BASE_DIR,"model/books.pkl"),"rb"))
similarity_scores = pickle.load(open(os.path.join(BASE_DIR,"model/similarity.pkl"),"rb"))

# Recommend function
def recommend(book_name):
    index = np.where(pt.index == book_name)[0][0]
    similar_items = sorted(
        list(enumerate(similarity_scores[index])),
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    data = []
    for i in similar_items:
        data.append(pt.index[i[0]])
    return data


# Page config
st.set_page_config(
    page_title="Book Recommender",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Book Recommender System")
st.write("Discover books similar to your favorites")

# Popular books section
st.header("🔥 Popular Books")

cols = st.columns(5)

for i, book in enumerate(popular_df.head(5).iterrows()):
    with cols[i]:
        st.image(book[1]['img_url'])
        st.write(book[1]['title'])
        st.caption(book[1]['author'])

st.divider()

# Recommendation section
st.header("🔍 Find Similar Books")

selected_book = st.selectbox(
    "Choose a book",
    pt.index.values
)

if st.button("Recommend"):

    recommendations = recommend(selected_book)

    cols = st.columns(5)

    for i in range(len(recommendations)):
        cols[i].write(recommendations[i])