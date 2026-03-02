import pandas as pd

class PopularityRecommender:
    def __init__(self, ratings):
        self.ratings = ratings
        self.popular_items = None

    def fit(self):
        self.popular_items = (
            self.ratings.groupby("movieId")["rating"]
            .mean()
            .sort_values(ascending=False)
        )

    def recommend(self, top_n=10):
        return self.popular_items.head(top_n)