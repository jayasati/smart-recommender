import os
import pickle
from surprise import SVD, Dataset, Reader


class SVDRecommender:
    def __init__(self, ratings):
        self.ratings = ratings
        self.model = None

    def fit(self):
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            self.ratings[['userId', 'movieId', 'rating']],
            reader
        )
        trainset = data.build_full_trainset()

        self.model = SVD(
            n_factors=50,
            n_epochs=10
        )

        self.model.fit(trainset)

    def predict(self, user_id, movie_id):
        return self.model.predict(user_id, movie_id).est

    def save(self, path="models/svd_model.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path="models/svd_model.pkl"):
        with open(path, "rb") as f:
            self.model = pickle.load(f)