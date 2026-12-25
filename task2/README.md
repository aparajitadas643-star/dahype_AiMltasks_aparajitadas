Task 2: Building a Sphere Recommendation System

## Dataset:

The MovieLens Latest Small dataset contains:
| Dataset Statistic | Count |
|---|---:|
| Total Users | 610 |
| Total Movies | 9,724 |
| Total Interactions | 100,836 |

The interactions were split into training and testing data using an 80:20 split for each user

## Models Implemented:

<<<<<<< HEAD
### Popularity Based Recommendation - 
ranks based on highest number of user interactions
### User Based Collaborative Filtering - 
finds users with similiar interaction histories and recommends movies they have interacted with.
### Item Based Collaborative Filtering - 
recommends movies the user has interacted with before
### Content Based Recommendation - 
uses movie genre to find relevent movies
### Bayesian Personalized Ranking - 
works by maximizing the posterior probability of a user preferring a known positive item over a randomly chosen negative item
=======
Popularity Based Recommendation - ranks based on highest number of user interactions
User Based Collaborative Filtering - finds users with similiar interaction histories and recommends movies they have interacted with.
Item Based Collaborative Filtering - recommends movies the user has interacted with before
Content Based Recommendation - uses movie genre to find relevent movies
Bayesian Personalized Ranking - works by maximizing the posterior probability of a user preferring a known positive item over a randomly chosen negative item
>>>>>>> d8102ca (Update Task 2 baseline backup)

## Evaluation Results

All models were evaluated using Precision@10, Recall@10, NDCG@10, Hit Rate@10 and Coverage.

<<<<<<< HEAD
| Model | Users Evaluated | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | 610 | 0.1393 | 0.0567 | 0.1570 | 0.5541 | 0.0061 |
| User-Based | 610 | 0.2338 | 0.1331 | 0.2673 | 0.7672 | 0.0637 |
| Item-Based | 610 | 0.2115 | 0.1211 | 0.2476 | 0.7443 | 0.0467 |
| Content-Based | 610 | 0.0111 | 0.0049 | 0.0127 | 0.1000 | 0.1570 |
| BPR | 610 | 0.1475 | 0.0602 | 0.1647 | 0.5770 | 0.0326 |
=======
BPR
Users evaluated: 610
Precision@10: 0.1475
Recall@10:    0.0602
NDCG@10:      0.1647
Hit Rate@10:  0.5770
Coverage:     0.0326
>>>>>>> d8102ca (Update Task 2 baseline backup)
