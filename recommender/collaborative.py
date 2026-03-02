import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


#Find users similar to you, then recommend what they liked.
class UserCF:
    def __init__(self, ratings, min_movie_ratings=50, max_users=5000):
        self.ratings = ratings
        self.min_movie_ratings = min_movie_ratings
        self.max_users = max_users
        self.user_item_matrix = None
        self.similarity_matrix = None
    
    #Training Phase
    def fit(self):
        # Step 1: Keep only movies rated by enough users (reduces columns drastically)
        movie_counts = self.ratings["movieId"].value_counts()
        popular_movies = movie_counts[movie_counts >= self.min_movie_ratings].index
        filtered = self.ratings[self.ratings["movieId"].isin(popular_movies)]

        # Step 2: Sample a manageable number of users (reduces rows)
        sample_users = filtered["userId"].unique()[:self.max_users]
        filtered = filtered[filtered["userId"].isin(sample_users)]

        print(f"Building matrix: {filtered['userId'].nunique()} users x {filtered['movieId'].nunique()} movies")

        # Step 3: Build the pivot table on the reduced dataset
        self.user_item_matrix = filtered.pivot_table(
            index="userId",
            columns="movieId",
            values="rating"
        ).fillna(0)

        self.similarity_matrix = cosine_similarity(self.user_item_matrix)


    # Inference Phase:
    def recommend(self, user_id, top_n=10):
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f"User {user_id} not found. They may have been excluded during sampling.")

        user_idx = self.user_item_matrix.index.get_loc(user_id)
        similarity_scores = self.similarity_matrix[user_idx]

        weighted_ratings = np.dot(similarity_scores, self.user_item_matrix)
        scores = weighted_ratings / (similarity_scores.sum() + 1e-9)  # avoid division by zero

        #if user have already seen movie dont recommend again
        user_rated = self.user_item_matrix.iloc[user_idx] > 0
        scores[user_rated] = 0

        top_items = np.argsort(scores)[-top_n:][::-1]
        return self.user_item_matrix.columns[top_items]