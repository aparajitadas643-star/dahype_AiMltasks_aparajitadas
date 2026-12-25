Task 2: Building a Sphere Recommendation System

Dataset:

The MovieLens Latest Small dataset contains:
610 users
9,724 movies
100,836 interactions
The interactions were split into training and testing data using an 80:20 split for each user

Models Implemented:

Popularity Based Recommendation - ranks based on highest number of user interactions
User Based Collaborative Filtering - finds users with similiar interaction histories and recommends movies they have interacted with.
Item Based Collaborative Filtering - recommends movies the user has interacted with before
Content Based Recommendation - uses movie genre to find relevent movies

Evaluation Results:

Popularity
Users evaluated: 610
Precision@10: 0.1393
Recall@10:    0.0567
NDCG@10:      0.1570
Hit Rate@10:  0.5541
Coverage:     0.0061

User-Based
Users evaluated: 610
Precision@10: 0.2338
Recall@10:    0.1331
NDCG@10:      0.2673
Hit Rate@10:  0.7672
Coverage:     0.0637

Item-Based
Users evaluated: 610
Precision@10: 0.2115
Recall@10:    0.1211
NDCG@10:      0.2476
Hit Rate@10:  0.7443
Coverage:     0.0467

Content-Based
Users evaluated: 610
Precision@10: 0.0111
Recall@10:    0.0049
NDCG@10:      0.0127
Hit Rate@10:  0.1000
Coverage:     0.1570

