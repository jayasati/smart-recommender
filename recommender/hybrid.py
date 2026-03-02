class HybridRecommender:
    def __init__(self, pop_model, svd_model):
        self.pop = pop_model
        self.svd = svd_model

    def recommend(self, user_id, all_movies, top_n=10):
        scores = {}

        for movie in all_movies:
            pop_score = self.pop.popular_items.get(movie, 0)
            svd_score = self.svd.predict(user_id, movie)

            final_score = 0.3 * pop_score + 0.7 * svd_score
            scores[movie] = final_score

        ranked_movies = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [movie for movie, _ in ranked_movies[:top_n]]