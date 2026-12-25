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

## Evaluation Results

All models were evaluated using Precision@10, Recall@10, NDCG@10, Hit Rate@10 and Coverage.

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 | Coverage |
|---|---:|---:|---:|---:|---:|
| Popularity-Based | 0.1393 | 0.0567 | 0.1570 | 0.5541 | 0.0061 |
| User-Based CF | 0.2338 | 0.1331 | 0.2673 | 0.7672 | 0.0637 |
| Item-Based CF | 0.2115 | 0.1211 | 0.2476 | 0.7443 | 0.0467 |
| Content-Based | 0.0111 | 0.0049 | 0.0127 | 0.1000 | 0.1570 |
| BPR | 0.1475 | 0.0602 | 0.1647 | 0.5770 | 0.0326 |
| LightGCN | 0.1725 | 0.0787 | 0.1919 | 0.6311 | 0.0136 |

## Observations

The results show that User-Based Collaborative Filtering performed best overall, achieving the highest Precision@10, Recall@10, NDCG@10 and Hit Rate@10. This suggests that users with similar interaction histories often have overlapping interests, making user similarity particularly useful for generating recommendations. Item-Based Collaborative Filtering also performed strongly, indicating that relationships between movies based on shared user interactions are valuable. LightGCN achieved better results than Popularity-Based and BPR recommendations across the ranking metrics, showing that learning user and movie representations through graph connections can capture useful interaction patterns. Content-Based Filtering had the lowest ranking performance, although it achieved the highest catalogue coverage, suggesting that genre similarity helps introduce a wider variety of movies but does not necessarily identify the most relevant ones. Overall, the results highlight the importance of collaborative interaction patterns, while also showing that recommendation quality and catalogue diversity do not always improve together.

