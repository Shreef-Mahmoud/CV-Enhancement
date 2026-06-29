from __future__ import annotations

from functools import lru_cache

_ALIAS_MAP: dict[str, str] = {
    "java":                      "Java Programming Language",
    "spring boot":               "Spring Boot",
    "spring":                    "Spring Boot",
    "python":                    "Python Programming Language",
    "async programming":         "Python Programming Language",
    "type hints":                "Python Programming Language",
    "dataclasses":               "Python Programming Language",
    "sql":                       "SQL",
    "structured query language": "SQL",
    "pytorch":                   "PyTorch",
    "tensorflow":                "TensorFlow",
    "keras":                     "Keras",
    "scikit-learn":              "Scikit-Learn",
    "sklearn":                   "Scikit-Learn",
    "jax":                       "JAX",
    "xgboost":                   "XGBoost",
    "lightgbm":                  "LightGBM",
    "hugging face":              "Hugging Face Transformers",
    "huggingface":               "Hugging Face Transformers",
    "hugging face transformers": "Hugging Face Transformers",
    "transformers":              "Hugging Face Transformers",
    "lora":                      "LoRA Fine-Tuning",
    "qlora":                     "LoRA Fine-Tuning",
    "fine-tuning":               "LLM Fine-Tuning",
    "fine tuning":               "LLM Fine-Tuning",
    "llm fine-tuning":           "LLM Fine-Tuning",
    "peft":                      "PEFT (Parameter-Efficient Fine-Tuning)",
    "rag":                       "RAG (Retrieval-Augmented Generation)",
    "retrieval augmented generation": "RAG (Retrieval-Augmented Generation)",
    "langchain":                 "LangChain",
    "lang chain":                "LangChain",
    "llamaindex":                "LlamaIndex",
    "llama index":               "LlamaIndex",
    "llama-index":               "LlamaIndex",
    "haystack":                  "Haystack",
    "vector database":           "Vector Databases",
    "vector db":                 "Vector Databases",
    "chromadb":                  "Vector Databases",
    "chroma":                    "Vector Databases",
    "pinecone":                  "Vector Databases",
    "weaviate":                  "Vector Databases",
    "qdrant":                    "Vector Databases",
    "milvus":                    "Vector Databases",
    "faiss":                     "Vector Databases",
    "fastapi":                   "FastAPI Python Web Framework",
    "flask":                     "Flask",
    "triton":                    "NVIDIA Triton Inference Server",
    "torchserve":                "TorchServe",
    "ray serve":                 "Ray Serve",
    "bento ml":                  "BentoML",
    "bentoml":                   "BentoML",
    "docker":                    "Docker Containerization",
    "kubernetes":                "Kubernetes Container Orchestration",
    "k8s":                       "Kubernetes Container Orchestration",
    "git":                       "Git Version Control",
    "github":                    "Git Version Control",
    "gitlab":                    "GitLab CI",
    "aws":                       "Amazon Web Services (AWS)",
    "azure":                     "Microsoft Azure",
    "gcp":                       "Google Cloud Platform (GCP)",
    "google cloud":              "Google Cloud Platform (GCP)",
    "eks":                       "AWS EKS (Elastic Kubernetes Service)",
    "aws eks":                   "AWS EKS (Elastic Kubernetes Service)",
    "elastic kubernetes service":"AWS EKS (Elastic Kubernetes Service)",
    "ecs":                       "AWS ECS (Elastic Container Service)",
    "aws ecs":                   "AWS ECS (Elastic Container Service)",
    "elastic container service": "AWS ECS (Elastic Container Service)",
    "lambda":                    "AWS Lambda (Serverless Functions)",
    "aws lambda":                "AWS Lambda (Serverless Functions)",
    "cloudformation":            "AWS CloudFormation",
    "aws cloudformation":        "AWS CloudFormation",
    "ec2":                       "AWS EC2",
    "aws ec2":                   "AWS EC2",
    "s3":                        "AWS S3",
    "aws s3":                    "AWS S3",
    "rds":                       "AWS RDS (Relational Database Service)",
    "aws rds":                   "AWS RDS (Relational Database Service)",
    "relational database service":"AWS RDS (Relational Database Service)",
    "sqs":                       "AWS SQS",
    "aws sqs":                   "AWS SQS",
    "spark":                     "Apache Spark",
    "apache spark":              "Apache Spark",
    "airflow":                   "Apache Airflow",
    "apache airflow":            "Apache Airflow",
    "dbt":                       "dbt Analytics Engineering Tool",
    "kafka":                     "Apache Kafka",
    "postgresql":                "PostgreSQL Relational Database",
    "postgres":                  "PostgreSQL Relational Database",
    "redis":                     "Redis In-Memory Database",
    "mongodb":                   "MongoDB NoSQL Database",
    "elasticsearch":             "Elasticsearch Search Database",
    "react":                     "React",
    "react.js":                  "React",
    "typescript":                "TypeScript",
    "node.js":                   "Node.js",
    "nodejs":                    "Node.js",
    "next.js":                   "Next.js",
    "pytest":                    "pytest Python Testing Framework",
    "github actions":            "GitHub Actions CI/CD",
    "terraform":                 "Terraform Infrastructure as Code",
    "datadog":                   "Datadog Observability",
    "sentry":                    "Sentry Error Tracking",
    "django":                    "Django Web Framework",
    "celery":                    "Celery Task Queue",
    "tailwind":                  "Tailwind CSS",
    "tailwind css":              "Tailwind CSS",
    "rest api":                  "REST APIs",
    "rest apis":                 "REST APIs",
}

_KEYWORD_SYNONYMS: dict[str, list[str]] = {
    "Java Programming Language":                   ["java"],
    "Spring Boot":                                 ["spring boot", "spring"],
    "Microservices Architecture":                  ["microservices", "microservice"],
    "Event-Driven Architecture":                   ["event-driven", "event driven"],
    "Pulumi":                                      ["pulumi"],
    "Prometheus":                                  ["prometheus"],
    "Grafana":                                     ["grafana"],
    "GraphQL API":                                 ["graphql"],
    "Jenkins CI/CD":                               ["jenkins"],
    "Python Programming Language":                 ["python"],
    "SQL":                                         ["sql"],
    "PyTorch":                                     ["pytorch"],
    "TensorFlow":                                  ["tensorflow"],
    "Keras":                                       ["keras"],
    "Scikit-Learn":                                ["scikit-learn", "sklearn"],
    "Hugging Face Transformers":                   ["hugging face", "huggingface", "transformers"],
    "LoRA Fine-Tuning":                            ["lora", "qlora"],
    "LLM Fine-Tuning":                             ["fine-tuning", "fine tuning", "finetuning"],
    "PEFT (Parameter-Efficient Fine-Tuning)":      ["peft"],
    "RAG (Retrieval-Augmented Generation)":        ["rag", "retrieval augmented"],
    "LangChain":                                   ["langchain", "lang chain"],
    "LlamaIndex":                                  ["llamaindex", "llama index"],
    "Vector Databases":                            ["vector db", "chromadb", "chroma", "pinecone",
                                                    "weaviate", "qdrant", "milvus", "faiss",
                                                    "vector database"],
    "FastAPI Python Web Framework":                ["fastapi"],
    "Flask":                                       ["flask"],
    "Docker Containerization":                     ["docker"],
    "Kubernetes Container Orchestration":          ["kubernetes", "k8s"],
    "Git Version Control":                         ["git"],
    "Microsoft Azure":                             ["azure"],
    "Amazon Web Services (AWS)":                   ["aws"],
    "AWS EKS (Elastic Kubernetes Service)":        ["eks", "aws eks", "elastic kubernetes"],
    "AWS ECS (Elastic Container Service)":         ["ecs", "aws ecs", "elastic container service"],
    "AWS Lambda (Serverless Functions)":           ["lambda", "aws lambda"],
    "AWS CloudFormation":                          ["cloudformation", "aws cloudformation"],
    "AWS EC2":                                     ["ec2", "aws ec2"],
    "AWS S3":                                      [" s3 ", "aws s3"],
    "AWS RDS (Relational Database Service)":       ["rds", "aws rds"],
    "AWS SQS":                                     ["sqs", "aws sqs"],
    "Google Cloud Platform (GCP)":                 ["gcp", "google cloud"],
    "PostgreSQL Relational Database":              ["postgresql", "postgres"],
    "Redis In-Memory Database":                    ["redis"],
    "MongoDB NoSQL Database":                      ["mongodb", "mongo"],
    "Apache Spark":                                ["spark"],
    "Apache Airflow":                              ["airflow"],
    "Apache Kafka":                                ["kafka"],
    "pytest Python Testing Framework":             ["pytest"],
    "GitHub Actions CI/CD":                        ["github actions"],
    "Terraform Infrastructure as Code":            ["terraform"],
    "Datadog Observability":                       ["datadog"],
    "Sentry Error Tracking":                       ["sentry"],
    "Django Web Framework":                        ["django"],
    "Celery Task Queue":                           ["celery"],
    "Tailwind CSS":                                ["tailwind css", "tailwind"],
    "REST APIs":                                   ["rest api", "rest apis"],
}

_PARENT_CHILDREN: dict[str, set[str]] = {
    "Python Programming Language": {
        "pytest Python Testing Framework",
        "FastAPI Python Web Framework",
        "Flask",
    },
    "LLM Fine-Tuning": {
        "LoRA Fine-Tuning",
    },
}

@lru_cache(maxsize=2048)
def canonicalize(raw: str) -> str:
    key = raw.strip().lower()
    if key in _ALIAS_MAP:
        return _ALIAS_MAP[key]
    best_alias, best_canonical = "", ""
    for alias, canonical in _ALIAS_MAP.items():
        if alias in key and len(alias) > len(best_alias):
            best_alias, best_canonical = alias, canonical
    return best_canonical if best_canonical else raw.strip()


def normalize_skills(skills: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in skills:
        c = canonicalize(raw)
        if c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    return out


def collapse_children(skills: list[str]) -> list[str]:
    skill_set = set(skills)
    suppressed: set[str] = set()
    for parent, children in _PARENT_CHILDREN.items():
        if parent in skill_set:
            suppressed |= children & skill_set
    return [s for s in skills if s not in suppressed]


def full_normalize(skills: list[str]) -> list[str]:
    return collapse_children(normalize_skills(skills))