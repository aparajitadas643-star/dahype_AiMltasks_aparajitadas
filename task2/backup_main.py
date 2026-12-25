# ============================================================
# BACKUP: BASELINE RECOMMENDATION SYSTEM
#
# This file contains the implementation of the following methods:
# 1. Popularity-Based Recommendation
# 2. User-Based Collaborative Filtering
# 3. Item-Based Collaborative Filtering
# 4. Content-Based Recommendation (Genre Similarity)
# 5. Bayesian Personalized Ranking
# 5. Cold-Start Recommendation for New Users
# 6. Cold-Start Recommendation for New Movies (New Spheres)
#
# Also includes evaluation using:
# Precision@10, Recall@10, NDCG@10, Hit Rate@10 and Coverage.
#
# This is the baseline version before implementing advanced
# recommendation methods such as BPR, RP3beta and LightGCN.
# ============================================================
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer


# Load data
ratings = pd.read_csv("task2/ratings.csv")
movies = pd.read_csv("task2/movies.csv")

interactions = ratings[["userId", "movieId"]].copy()
interactions["joined"] = 1

# Split interactions into training and testing data for each user
train_list = []
test_list = []

for user_id, user_data in interactions.groupby("userId"):
    user_data = user_data.sample(frac=1, random_state=42)
    split_point = int(len(user_data) * 0.8)
    train_list.append(user_data.iloc[:split_point])
    test_list.append(user_data.iloc[split_point:])

train_interactions = pd.concat(train_list)
test_interactions = pd.concat(test_list)

print("Training interactions:", len(train_interactions))
print("Testing interactions:", len(test_interactions))

candidate_movie_ids = set(train_interactions["movieId"].unique())
print("Movies in common candidate catalogue:", len(candidate_movie_ids))


# Popularity-based recommendations
movie_popularity = train_interactions.groupby("movieId")["joined"].sum()
movie_popularity = movie_popularity.sort_values(ascending=False)

popular_movies = movie_popularity.reset_index()
popular_movies = pd.merge(popular_movies, movies, on="movieId")
popular_movies = popular_movies.rename(
    columns={"joined": "number_of_users"}
)

print("\nTop 10 popular movies:")
print(popular_movies.head(10))


def recommend_popular_movies(user_id, n=10):
    watched_movies = train_interactions[
        train_interactions["userId"] == user_id
    ]["movieId"]

    recommendations = popular_movies[
        ~popular_movies["movieId"].isin(watched_movies)
    ]

    return recommendations.head(n)


# User-based collaborative filtering
train_matrix = train_interactions.pivot(
    index="userId",
    columns="movieId",
    values="joined"
).fillna(0)

user_matrix = train_matrix.values
user_similarity = cosine_similarity(user_matrix)


def recommend_user_based(user_id, n=10, k=10):
    user_index = train_matrix.index.get_loc(user_id)

    similarity_scores = user_similarity[user_index].copy()
    similarity_scores[user_index] = -1

    similar_users = np.argsort(similarity_scores)[-k:][::-1]

    similar_user_movies = user_matrix[similar_users]
    movie_scores = np.dot(
        similarity_scores[similar_users],
        similar_user_movies
    )

    watched_movies = user_matrix[user_index]
    movie_scores[watched_movies > 0] = -1

    top_movies = np.argsort(movie_scores)[::-1][:n]
    recommended_movie_ids = train_matrix.columns[top_movies]

    recommendations = movies[
        movies["movieId"].isin(recommended_movie_ids)
    ].copy()

    recommendations["score"] = recommendations["movieId"].map(
        dict(zip(train_matrix.columns, movie_scores))
    )

    return recommendations.sort_values("score", ascending=False)


print("\nUser-based recommendations:")
print(recommend_user_based(1))


# Item-based collaborative filtering
item_similarity = cosine_similarity(user_matrix.T)


def recommend_item_based(user_id, n=10):
    user_ratings = train_matrix.loc[user_id]

    movie_scores = np.dot(item_similarity, user_ratings.values)
    movie_scores = pd.Series(
        movie_scores,
        index=train_matrix.columns
    )

    watched_movies = user_ratings[user_ratings > 0].index
    movie_scores = movie_scores.drop(watched_movies)
    movie_scores = movie_scores.sort_values(ascending=False)

    top_movies = movie_scores.head(n)

    recommendations = movies[
        movies["movieId"].isin(top_movies.index)
    ].copy()

    recommendations["score"] = recommendations["movieId"].map(top_movies)

    return recommendations.sort_values("score", ascending=False)


print("\nItem-based recommendations:")
print(recommend_item_based(1))


# Cold start: new users
def recommend_new_user(n=10):
    recommendations = popular_movies.head(n).copy()
    return recommendations


print("\nRecommendations for a new user:")
print(recommend_new_user())


# Identify movies with no interactions in the training data
joined_movie_ids = train_interactions["movieId"].unique()

new_movies = movies[
    ~movies["movieId"].isin(joined_movie_ids)
].copy()

print("Movies with no training interactions:", len(new_movies))
print(new_movies.head(10))


# Content-based recommendations using movie genres
movies["genres_list"] = movies["genres"].str.split("|")

mlb = MultiLabelBinarizer()
genre_matrix = mlb.fit_transform(movies["genres_list"])

genre_features = pd.DataFrame(
    genre_matrix,
    columns=mlb.classes_,
    index=movies["movieId"]
)

print("Genre matrix shape:", genre_features.shape)
print(genre_features.head())

movie_similarity = cosine_similarity(genre_features)

movie_similarity = pd.DataFrame(
    movie_similarity,
    index=genre_features.index,
    columns=genre_features.index
)

print("Movie similarity shape:", movie_similarity.shape)
print(movie_similarity.iloc[:5, :5])


def recommend_content_based(user_id, n=10):
    watched_movies = train_interactions[
        train_interactions["userId"] == user_id
    ]["movieId"].tolist()

    movie_scores = movie_similarity[watched_movies].sum(axis=1)
    movie_scores = movie_scores.drop(watched_movies)

    movie_scores = movie_scores[
        movie_scores.index.isin(candidate_movie_ids)
    ]

    movie_scores = movie_scores.sort_values(ascending=False)
    top_movies = movie_scores.head(n)

    recommendations = movies[
        movies["movieId"].isin(top_movies.index)
    ].copy()

    recommendations["score"] = recommendations["movieId"].map(top_movies)

    return recommendations.sort_values("score", ascending=False)


print("\nContent-based recommendations:")
print(recommend_content_based(1))


# Cold start: new movies
def recommend_new_movies(user_id, n=10):
    watched_movies = train_interactions[
        train_interactions["userId"] == user_id
    ]["movieId"].tolist()

    new_movie_ids = new_movies["movieId"].tolist()

    scores = movie_similarity.loc[
        new_movie_ids, watched_movies
    ].mean(axis=1)

    scores = scores.sort_values(ascending=False)

    recommendations = new_movies[
        new_movies["movieId"].isin(scores.head(n).index)
    ].copy()

    recommendations["score"] = recommendations["movieId"].map(scores)

    return recommendations.sort_values("score", ascending=False)


print("\nRecommendations for new movies:")
print(recommend_new_movies(1))


# Map user and movie IDs to matrix positions
user_ids = train_matrix.index.tolist()
movie_ids = train_matrix.columns.tolist()

user_id_map = {
    user_id: index
    for index, user_id in enumerate(user_ids)
}

movie_id_map = {
    movie_id: index
    for index, movie_id in enumerate(movie_ids)
}

# Store positive movies for each user
user_positive_items = {}

for user_index, user_id in enumerate(user_ids):

    positive_movies = train_interactions[
        train_interactions["userId"] == user_id
    ]["movieId"].tolist()

    user_positive_items[user_index] = {
        movie_id_map[movie_id]
        for movie_id in positive_movies
    }


# Train BPR model
def train_bpr(
    factors=32,
    epochs=10,
    learning_rate=0.01,
    regularization=0.01
):

    number_of_users = len(user_ids)
    number_of_movies = len(movie_ids)

    rng = np.random.default_rng(42)

    # Initialise latent factors
    user_factors = rng.normal(
        0, 0.1, (number_of_users, factors)
    )

    movie_factors = rng.normal(
        0, 0.1, (number_of_movies, factors)
    )

    # Positive user-movie interactions
    positive_pairs = train_interactions[
        ["userId", "movieId"]
    ].to_numpy().copy()

    for epoch in range(epochs):
        positive_pairs = positive_pairs.copy()
        rng.shuffle(positive_pairs)

        for user_id, positive_movie_id in positive_pairs:

            user_index = user_id_map[user_id]
            positive_movie_index = movie_id_map[positive_movie_id]

            # Sample a negative movie
            negative_movie_index = rng.integers(number_of_movies)

            while negative_movie_index in user_positive_items[user_index]:
                negative_movie_index = rng.integers(number_of_movies)

            # Get latent vectors
            user_vector = user_factors[user_index].copy()
            positive_vector = movie_factors[positive_movie_index].copy()
            negative_vector = movie_factors[negative_movie_index].copy()

            # Calculate scores
            positive_score = np.dot(user_vector, positive_vector)
            negative_score = np.dot(user_vector, negative_vector)

            score_difference = positive_score - negative_score

            # BPR gradient
            gradient = 1.0 / (1.0 + np.exp(np.clip(score_difference, -50, 50)))

            # Update user factors
            user_factors[user_index] += learning_rate * (
                gradient * (positive_vector - negative_vector)
                - regularization * user_vector
            )

            # Update positive movie factors
            movie_factors[positive_movie_index] += learning_rate * (
                gradient * user_vector
                - regularization * positive_vector
            )

            # Update negative movie factors
            movie_factors[negative_movie_index] += learning_rate * (
                -gradient * user_vector
                - regularization * negative_vector
            )

        print(f"BPR Epoch {epoch + 1}/{epochs} completed")

    return user_factors, movie_factors


# Train the model
bpr_user_factors, bpr_movie_factors = train_bpr()


# Generate BPR recommendations
def recommend_bpr(user_id, n=10):

    if user_id not in user_id_map:
        return recommend_new_user(n)

    user_index = user_id_map[user_id]

    # Calculate scores for all movies
    scores = np.dot(
        bpr_movie_factors,
        bpr_user_factors[user_index]
    )

    # Exclude movies already interacted with
    watched_movies = user_positive_items[user_index]

    scores[list(watched_movies)] = -np.inf

    # Select top recommendations
    top_indices = np.argsort(scores)[::-1][:n]

    recommended_movie_ids = [
        movie_ids[index]
        for index in top_indices
    ]

    recommendations = movies[
        movies["movieId"].isin(recommended_movie_ids)
    ].copy()

    recommendations["score"] = recommendations["movieId"].map(
        dict(zip(recommended_movie_ids, scores[top_indices]))
    )

    return recommendations.sort_values(
        "score", ascending=False
    )


# Display BPR recommendations
print("\nBPR recommendations:")
print(recommend_bpr(1))


# Evaluate recommendation models
def evaluate_model(recommendation_function, k=10):

    precisions = []
    recalls = []
    ndcgs = []
    hit_rates = []

    recommended_movies = set()

    # Precompute NDCG discounts
    discounts = 1.0 / np.log2(np.arange(2, k + 2))

    # Find users who have relevant test interactions
    eligible_users = []

    for user_id in test_interactions["userId"].unique():

        actual_movies = set(
            test_interactions[
                test_interactions["userId"] == user_id
            ]["movieId"]
        ).intersection(candidate_movie_ids)

        if actual_movies:
            eligible_users.append(user_id)

    # Evaluate each eligible user
    for user_id in eligible_users:

        recommendations = recommendation_function(user_id, n=k)
        # Check whether the model returned k recommendations
        if len(recommendations) < k:
            print("Warning: fewer than", k, "recommendations for user", user_id)
        recommended_list = recommendations.head(k)["movieId"].tolist()
        recommended_ids = set(recommended_list)

        recommended_movies.update(recommended_ids)

        actual_movies = set(
            test_interactions[
                test_interactions["userId"] == user_id
            ]["movieId"]
        ).intersection(candidate_movie_ids)

        relevant_movies = actual_movies.intersection(recommended_ids)

        # Precision@k
        precision = len(relevant_movies) / k

        # Recall@k
        recall = len(relevant_movies) / len(actual_movies)

        # Hit Rate@k
        hit = 1.0 if len(relevant_movies) > 0 else 0.0

        # NDCG@k
        relevance = np.array([
            1.0 if movie_id in actual_movies else 0.0
            for movie_id in recommended_list
        ])

        dcg = np.sum(relevance * discounts[:len(relevance)])

        ideal_hits = min(len(actual_movies), k)
        idcg = np.sum(discounts[:ideal_hits])

        ndcg = dcg / idcg if idcg > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        ndcgs.append(ndcg)
        hit_rates.append(hit)

    # Catalogue coverage
    coverage = len(recommended_movies) / len(candidate_movie_ids)

    return (
        np.mean(precisions),
        np.mean(recalls),
        np.mean(ndcgs),
        np.mean(hit_rates),
        coverage,
        len(eligible_users)
    )


# Recommendation models to compare
models = {
    "Popularity": recommend_popular_movies,
    "User-Based": recommend_user_based,
    "Item-Based": recommend_item_based,
    "Content-Based": recommend_content_based,
    "BPR": recommend_bpr
}


# Compare all models
print("\nMODEL COMPARISON")
print("Candidate catalogue:", len(candidate_movie_ids))

for name, function in models.items():

    precision, recall, ndcg, hit_rate, coverage, users_evaluated = evaluate_model(function)

    print(f"\n{name}")
    print("Users evaluated:", users_evaluated)
    print(f"Precision@10: {precision:.4f}")
    print(f"Recall@10:    {recall:.4f}")
    print(f"NDCG@10:      {ndcg:.4f}")
    print(f"Hit Rate@10:  {hit_rate:.4f}")
    print(f"Coverage:     {coverage:.4f}")
