# CometConnect: A personalized event recommendation program for the students of UT Dallas

https://cometconnect.streamlit.app

### Overview
CometConnect aims to be a personalized event recommendation program for the students of UT Dallas to use when finding events aimed to align with their interests. By helping students, I am to create a closer community within UT Dallas and promote a better student life.

### Current project status
As of the 24th December, the application is now live at https://cometconnect.streamlit.app. While this application is live, I will continue to update and improve models, settings and more based on feedback given by students. The website is autonomous with daily updates for events.

### Problem Statement
There are a multitude of campus events that occur throughout the year, however, recognizing the events that appeal to students with specific interests can be time consuming. CometConnect aims to combat this issue by allowing students to input their interests and provide a list of recommended events that are suitable to them.

### GitHub repository structure

```text
CometConnect/
│
├── .github/                              # GitHub Actions automation workflows
├── .streamlit/                           # Streamlit application configuration
├── artifacts/                            # Production datasets and semantic embeddings
├── benchmark_results/                    # Model evaluation and benchmarking results
├── cpu_benchmark/                        # CPU benchmarking scripts and experimental inputs
├── src/                                  # Modular production Python code
│
├── DataCollection_UTDEvents.ipynb         # API exploration and data collection
├── DataCleaning_CometCalendar.ipynb       # Data cleaning and preprocessing
├── UTDRecommendationModel.ipynb           # Model development and evaluation
├── ProductionDevelopment.ipynb           # Production development and testing history
│
├── utd_eventsData.csv                    # Original raw event dataset
├── utd_events_Cleaned_Data.csv           # Cleaned historical event dataset
├── UTDCometCalendar_evaluation_data_complete.csv  # Initial relevance labels
├── UTDcometconnect_additional_labels.xlsx         # Additional relevance labels
├── cometconnect_unified_labels.csv       # Combined relevance evaluation dataset
│
├── app.py                                # Streamlit application
├── refresh_data.py                       # Automated production data refresh pipeline
├── requirements.txt                      # Python dependencies
├── .gitattributes                        # Git file-handling configuration
├── .gitignore                            # Git exclusion rules
└── README.md                             # Project documentation
```

### Production Source Code

```text
src/
├── data_collection.py       # API integration and event collection
├── preprocessing.py         # Event and occurrence preprocessing
├── event_filtering.py       # Campus event suitability filtering
├── eligibility.py           # Time-based event eligibility
├── embedding_pipeline.py   # Model loading and embedding generation
├── recommender.py           # Semantic similarity and recommendation ranking
└── artifact_store.py        # Artifact validation and versioned snapshot management
```

### Installation instructions local
Python 3.12 recommended
1. Clone repository: git clone https://github.com/Prakash4684/CometConnect.git cd CometConnect
2. Create virtual environment: python3.12 -m venv .venv source .venv/bin/activate
3. Install dependencies: python -m pip install -r requirements.txt
4. Launch application python: -m streamlit run app.py
5. Manual refresh of dataset: python refresh_data.py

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
- Systematic data redaction via privacy audit

### Materials/Libraries
- Python: Programming
- Pandas: Data processing
- NumPy: Data processing
- Scikit-learn: Traditional natural language processing
- PyTorch: Deep learning framework
- Sentence Transformers: Semantic natural language processing
- Matplotlib: Data visualization
- Seaborn: Data visualization
- Requests: Integration of APIs and autonomous data collection
- Beautiful Soup: HTML parsing 
- JupyterLab: Model development and analysis
- VS Code: Production code development
- Git and GitHub: Automation and version control
- Streamlit Community Cloud: Website deployment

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
- Initial testing was conducted using 250 events, with predetermined student profiles so it is not yet seen how it may perform with larger sample sizes
- Recommendation quality was evaluated using manual relevance judgements of one person rather than multiple students
- Benchmarks computed on a M4 Macbook Pro with an M4 chip.
- The deployment structure may affect the latency, memory consumption

### Author

Prakash Padala
Masters of Science student in Data science & Statistics.
Developed independently in an end-to-end data science and machine learning project

CometConnect is independent and not an official University of Texas at Dallas application

