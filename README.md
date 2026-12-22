# CometConnect: A personalized event recommendation program for the students of UT Dallas

### Overview
CometConnect aims to be a personalized event recommendation program for the students of UT Dallas to use when finding events aimed to align with their interests. By helping students, I am to create a closer community within UT Dallas and promote a better student life.

### Current project status
The sentence-transformers/all-MiniLM-L6-v2 Model has been chosen through evaluation and testing based on effectiveness in event recommendations from student interests, along with computational resources and its efficiency. Now I am to implement the application.

### Problem Statement
There are a multitude of campus events that occur throughout the year, however, recognizing the events that appeal to students with specific interests can be time consuming. CometConnect aims to combat this issue by allowing students to input their interests and provide a list of recommended events that are suitable to them.

### Skills/Methods
- Automated API data collection
- Data cleaning and data analysis
- Feature engineering
- Text preprocessing
- Simple models: TF-IDF, unigram, bigram
- Semantic embedding models: MiniLM, MPNet, BGE-base
- Manual relevance annotation
- Cosine similarity ranking
- Precision@5, Precision@10, NDCG@5 evaluation
- Computational benchmarking
- Latency and runtime memory analysis
- Model selection

### Materials/Libraries
- Python
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- Sentence Transformers
- Matplotlib
- Seaborn
- Requests
- Beautiful Soup
- JupyterLab
- Git and GitHub

### Model analysis 

|Model|P@5|P@10|NDCG@5|
|--|--|--|--|
|BGE-base|0.88|0.74|0.9030|
|MPNet|0.88|0.86|0.8941|
|MiniLM|0.84|0.76|0.8631|
|TF-IDF unigram|0.68|0.64|0.6826|
|TF-IDF bigram|0.64|0.64|0.6339|
|TF-IDF separate interests|0.60|0.62|0.6000|

|Model|CPU threads|Mean latency|P95 latency|Parameters|
|--|--|--|--|--|
|BGE-base|8|28.07ms|29.97ms|109.5M|
|MPNet|8|21.88ms|23.86ms|109.5M|
|MiniLM|2|5.43ms|6.11ms|22.7M|

(Benchmarks represent local recommendation requests and do not include network and/or application interface overhead)
(Performed on MacBook Pro - M4 Pro chip, 24GB Ram Memory)

### Potential limitations
- Experiment was conducted using 250 events, with predetermined student profiles so it is not yet seen how it may perform with larger sample sizes
- Recommendation quality was evaluated using manual relevance judgements of one person rather than multiple students
- Benchmarks computed on a M4 Macbook Pro with an M4 chip.
- The deployment structure may affect the latency, memory consumption
