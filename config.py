GROQ_API_KEY    = ""
LLM_MODEL       = "llama-3.3-70b-versatile"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

LOCAL_MODEL_ENABLED    = True
LOCAL_BASE_MODEL       = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
LOCAL_ADAPTER_PATH     = "./Lora Adaptor (LLama 3.1 8B)" 
LOCAL_MODEL_DEVICE     = "cuda"  #cpu
LOCAL_MODEL_MAX_NEW_TOKENS = 512
LOCAL_MODEL_TEMPERATURE    = 0.2

LLM_MAX_RETRIES = 3
LLM_RETRY_DELAY = 2.0   

OUTPUT_CSV = "recommendations.csv"

EMBEDDING_BATCH_SIZE   = 256
PARTIAL_HIGH           = 0.78
PARTIAL_LOW            = 0.55
CLOUD_PARTIAL_LOW      = 0.70
SEMANTIC_MISSING_THRESHOLD = 0.45

CLOUD_SPECIFIC_SKILLS: set[str] = {
    "AWS EKS (Elastic Kubernetes Service)",
    "AWS Lambda (Serverless Functions)",
    "AWS RDS (Relational Database Service)",
    "AWS ECS (Elastic Container Service)",
    "AWS CloudFormation",
    "AWS EC2",
    "AWS S3",
    "AWS SQS",
}

MAX_CONCURRENT_SKILLS = 3
COURSES_PER_SKILL     = 10   
_SEARCH_DELAY         = 1.5  
_SEARCH_RETRIES       = 3    

RERANKER_TOP_K  = 3   

DEBUG = False