import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


#It recommends:Movies that have similar genres.

#Genres → Vectorization → Cosine Similarity → Top Similar Movies

class ContentBasedRecommender:
    def __init__(self, movies_df):
        self.movies_df = movies_df
        self.similarity_matrix = None
        self.indices = None

    def fit(self):
        vectorizer = CountVectorizer(tokenizer=lambda x: x.split("|")) #CountVectorizer → Converts text into numerical vectors
        genre_matrix = vectorizer.fit_transform(self.movies_df["genres"])

        self.similarity_matrix = cosine_similarity(genre_matrix)
        self.indices = pd.Series(
            self.movies_df.index,
            index=self.movies_df["movieId"]
        )

    def recommend_similar(self, movie_id, top_n=10):
        idx = self.indices[movie_id]
        similarity_scores = list(enumerate(self.similarity_matrix[idx]))
        similarity_scores = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )[1:top_n+1]

        movie_indices = [i[0] for i in similarity_scores]
        return self.movies_df.iloc[movie_indices]