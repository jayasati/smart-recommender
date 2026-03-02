import streamlit as st
import pandas as pd
import pickle

from recommender.popularity import PopularityRecommender
from recommender.matrix_factorization import SVDRecommender
from recommender.hybrid import HybridRecommender
from recommender.content_based import ContentBasedRecommender

# -----------------------------
# Load Data
# -----------------------------
ratings = pd.read_csv("data/ratings.csv")
movies_df = pd.read_csv("data/movies.csv")

content_model = ContentBasedRecommender(movies_df)
content_model.fit()

# -----------------------------
# Load Popularity Model
# -----------------------------
pop_model = PopularityRecommender(ratings)
pop_model.fit()

# -----------------------------
# Load SVD Model
# -----------------------------
svd_model = SVDRecommender(ratings)
svd_model.load("models/svd_model.pkl")

class LoadedSVD:
    def __init__(self, model):
        self.model = model

    def predict(self, user_id, movie_id):
        return self.model.predict(user_id, movie_id).est


# -----------------------------
# Hybrid Model
# -----------------------------
hybrid = HybridRecommender(pop_model, svd_model)

all_movies = ratings["movieId"].unique()

# -----------------------------
# UI
# -----------------------------
st.title("🎬 Smart Movie Recommender")

user_id = st.number_input(
    "Enter User ID",
    min_value=int(ratings["userId"].min()),
    max_value=int(ratings["userId"].max()),
)

if user_id not in ratings["userId"].unique():
    st.write("New user detected. Showing popular movies.")
    popular = pop_model.recommend(top_n=10)
    popular_titles = movies_df[movies_df["movieId"].isin(popular.index)]
    st.write(popular_titles[["title", "genres"]])
else:
    recommendations = hybrid.recommend(user_id, all_movies, top_n=10)
    recommended_movies = movies_df[movies_df["movieId"].isin(recommendations)]
    st.write(recommended_movies[["title", "genres"]])

if st.button("Recommend"):
    recommendations = hybrid.recommend(user_id, all_movies, top_n=10)
    st.write("Top Recommendations:")

    recommended_movies = movies_df[movies_df["movieId"].isin(recommendations)]
    st.write(recommended_movies[["title", "genres"]])

st.subheader("Find Similar Movies")
selected_movie = st.selectbox(
    "Choose a movie",
    movies_df["title"].values
)

if st.button("Find Similar"):
    movie_id = movies_df[movies_df["title"] == selected_movie]["movieId"].values[0]
    similar_movies = content_model.recommend_similar(movie_id)
    st.write(similar_movies[["title", "genres"]])