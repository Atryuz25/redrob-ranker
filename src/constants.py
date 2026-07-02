from datetime import date

TODAY = date(2026, 7, 2)  # or use date.today() at runtime

SERVICES_COMPANIES = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mindtree"
}

# Fictional-but-recurring company names in this dataset that are clearly
# generic corporate filler (not signal either way) — treat as neutral/product.
NEUTRAL_FICTIONAL_COMPANIES = {
    "dunder mifflin", "globex inc", "stark industries", "acme corp",
    "initech", "pied piper", "hooli", "wayne enterprises"
}

# Real product/tech companies seen in the pool — treat as strong product-co signal
KNOWN_PRODUCT_COMPANIES = {
    "swiggy", "zomato", "ola", "uber", "flipkart", "cred", "razorpay",
    "mad street den", "google", "meta", "amazon", "microsoft"
}

ML_TITLE_KEYWORDS = [
    "machine learning", "ml engineer", "ai engineer", "applied scientist",
    "data scientist", "research scientist", "search engineer",
    "ranking", "recommendation", "nlp engineer", "recommendation systems",
    "retrieval", "ai/ml"
]

PRODUCTION_ML_PHRASES = [
    "embeddings", "vector search", "ranking model", "retrieval",
    "a/b test", "shipped", "in production", "production system",
    "recommendation system", "learning to rank", "learning-to-rank",
    "feature pipeline", "click-through", "offline-online correlation",
    "revenue-per-search", "hybrid search", "dense retrieval"
]

MUST_HAVE_SKILLS = {
    # canonical_name: [synonyms/variants to match against skills[].name, lowercased]
    "embeddings": ["embeddings", "sentence transformers", "sentence-transformers"],
    "vector_db": ["pinecone", "weaviate", "qdrant", "milvus", "opensearch",
                  "elasticsearch", "faiss"],
    "python": ["python"],
    "eval_frameworks": ["ndcg", "mrr", "map", "a/b testing", "evaluation"],
}

NICE_TO_HAVE_SKILLS = {
    "fine_tuning": ["lora", "qlora", "peft", "fine-tuning llms", "fine tuning llms"],
    "ltr": ["xgboost", "lightgbm", "learning to rank"],
    "distributed": ["kubernetes", "kafka", "spark", "distributed systems"],
}

CV_SPEECH_ROBOTICS_SKILLS = {
    "opencv", "yolo", "gans", "image classification", "object detection",
    "speech recognition", "tts", "cnn"
}

NLP_IR_SKILLS = {
    "nlp", "embeddings", "faiss", "pinecone", "weaviate", "qdrant",
    "milvus", "opensearch", "elasticsearch", "information retrieval",
    "bm25", "sentence transformers", "hugging face transformers",
    "prompt engineering", "langchain", "vector search"
}

BOILERPLATE_AI_CURIOUS_PHRASE = "curious about how ai tools could augment my work"

PREFERRED_LOCATIONS = {"pune", "noida"}
WELCOME_LOCATIONS = {"hyderabad", "pune", "mumbai", "delhi", "noida", "gurgaon", "gurugram"}

JD_QUERY_TEXT = """
Senior AI Engineer founding team embeddings retrieval ranking large language models
fine-tuning vector database Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS
production deployment embedding drift index refresh retrieval quality regression
evaluation framework NDCG MRR MAP offline online correlation A/B testing
Python recommendation system search ranking model shipped production candidate matching
hybrid retrieval LLM re-ranking learning to rank XGBoost LightGBM
""".strip()
