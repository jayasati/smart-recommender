import pandas as pd
import pickle
from recommender.popularity import PopularityRecommender
from recommender.collaborative import UserCF
from recommender.matrix_factorization import SVDRecommender
from evaluation.metrics import rmse_score

# Load dataset
ratings = pd.read_csv("data/ratings.csv")

print("Dataset Loaded")
print("Users:", ratings["userId"].nunique())
print("Movies:", ratings["movieId"].nunique())

# -------------------------
# Popularity Model
# -------------------------
pop_model = PopularityRecommender(ratings)
pop_model.fit()
print("Popularity Model Trained")

# -------------------------
# Collaborative Filtering
# -------------------------
cf_model = UserCF(ratings)
cf_model.fit()
print("Collaborative Filtering Model Trained")

# -------------------------
# SVD Model
# -------------------------
svd_model = SVDRecommender(ratings)
svd_model.fit()
svd_model.save("models/svd_model.pkl")
print("SVD Model Trained and Saved")

print("Training Complete ✅")