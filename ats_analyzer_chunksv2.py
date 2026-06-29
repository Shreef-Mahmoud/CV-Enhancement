from __future__ import annotations

import re
import unicodedata
import nltk
import spacy
import torch
import numpy as np
from typing import Any, Dict, List, Tuple
from sentence_transformers import SentenceTransformer, util
from keybert import KeyBERT
from nltk.corpus import stopwords

nltk.download(["stopwords", "wordnet"], quiet=True)

SECTION_PATTERNS: Dict[str, re.Pattern] = {
    "summary": re.compile(
        r"\b(summary|professional\s+summary|profile|objective|"
        r"career\s+objective|about\s+me|overview|introduction)\b",
        re.I,
    ),
    "experience": re.compile(
        r"\b(work\s*experience|professional\s*experience|employment|"
        r"work\s*history|career\s*history|professional\s*background|"
        r"relevant\s*experience|internship[s]?|freelance|"
        r"consulting\s*experience|positions?\s*held)\b",
        re.I,
    ),
    "skills": re.compile(
        r"\b(technical\s*skill[s]?|key\s*skil+s?|skil+s?|"
        r"core\s*competenc(?:y|ies)|competenc(?:y|ies)|"
        r"technolog(?:y|ies)|tools?\s*(?:&|and)?\s*technolog(?:y|ies)|"
        r"proficienc(?:y|ies)|expertise|tech\s*stack|hard\s*skill[s]?|"
        r"soft\s*skill[s]?|languages?\s*(?:&|and)?\s*frameworks?)\b",
        re.I,
    ),
    "projects": re.compile(
        r"\b(projects?|personal\s*projects?|side\s*projects?|portfolio|"
        r"open[\s\-]*source|github\s*projects?|key\s*projects?|"
        r"notable\s*projects?|selected\s*projects?)\b",
        re.I,
    ),
    "education": re.compile(
        r"\b(education|academic(?:\s*background)?|university|degree|"
        r"bachelor|master|ph\.?d\.?|mba|qualifications|coursework)\b",
        re.I,
    ),
    "certifications": re.compile(
        r"\b(certifications?|certificates?|licen[sc]es?|accreditations?|"
        r"professional\s*development|courses?|badges?|credentials?)\b",
        re.I,
    ),
    "publications": re.compile(
        r"\b(publications?|research|papers?|articles?|journals?|"
        r"conference[s]?|proceedings?|preprints?)\b",
        re.I,
    ),
    "volunteering": re.compile(
        r"\b(volunteer(?:ing)?|community\s*service|extracurricular|"
        r"activities|leadership\s*activities)\b",
        re.I,
    ),
}

WEIGHT_PROFILES: Dict[str, Dict[str, float]] = {
    "tech": {
        "skills":         0.35,
        "experience":     0.35,
        "projects":       0.18,
        "certifications": 0.07,
        "education":      0.05,
    },
    "business": {
        "experience":     0.55,
        "skills":         0.25,
        "education":      0.12,
        "certifications": 0.08,
    },
    "general": {
        "experience":     0.55,
        "skills":         0.30,
        "education":      0.15,
    },
}


_TECH_SIGNALS = {
    "python", "java", "javascript", "typescript", "golang", "rust", "kotlin",
    "swift", "c++", "c#", "ruby", "scala", "react", "angular", "vue", "node",
    "django", "flask", "fastapi", "spring", "aws", "azure", "gcp", "docker",
    "kubernetes", "terraform", "ansible", "ci/cd", "devops", "mlops",
    "machine learning", "deep learning", "neural network", "nlp", "llm",
    "data engineering", "data science", "sql", "nosql", "mongodb", "postgres",
    "redis", "kafka", "spark", "hadoop", "git", "linux", "microservices",
    "api", "rest", "graphql", "cloud", "backend", "frontend", "fullstack",
    "software engineer", "developer", "architect", "sre", "platform",
    "infrastructure", "agile", "scrum", "devops engineer", "data engineer",
    "ml engineer", "ai engineer", "qa engineer", "test automation",
}

_BUSINESS_SIGNALS = {
    "sales", "marketing", "customer service", "account management", "crm",
    "revenue", "client", "stakeholder", "business development", "operations",
    "finance", "accounting", "hr", "human resources", "supply chain",
    "logistics", "procurement", "consulting", "strategy", "business analyst",
}

_UNIVERSAL_STOPWORDS = {

    "role", "job", "position", "responsibilities", "requirements",
    "candidate", "ability", "including", "using", "working", "responsible",
    "managing", "seeking", "about", "title", "dynamic", "proactive",
    "excellent", "strong", "new", "related", "provide", "ensure", "work",
    "need", "efficiently", "effectively", "join", "opportunity",
    "passionate", "motivated", "self-starter", "ideal", "team",
    "experience", "timely", "manner", "channels", "address", "complex",

    "feature", "model", "models", "service", "services", "system",
    "systems", "pipeline", "pipelines", "data", "based", "driven",
    "software", "engineer", "fullstack", "apis", "node", "stack",
    "senior", "junior", "manager", "lead", "architect",
    "developer", "development", "application", "applications",

    "mena", "region", "cairo", "egypt", "remote", "hybrid", "onsite",
    "startup", "company", "labs", "ventures", "solutions", "technologies",
    "techvision", "techvisionlabs",

    "timely manner", "mentoring new", "address complex", "software office",
    "excellent communication", "problem solving", "high volume",
    "work independently", "cross functional", "team members",
    "conflict resolution skills", "communication skills",
    "job title", "our team", "we are", "looking for", "the role",
    "about the role", "the ideal", "ideal candidate", "team player",
    "high quality", "join platform", "looking senior", "looking skilled",
    "build maintain", "work rest", "join team", "seeking candidate",
    "about role", "role seeking", "requirements years", "experience years",
    "deploy services", "cd pipelines", "build deploy",

    "salary benchmarked", "hybrid work", "mena region", "paced agile",
    "product managers", "learning budget", "health insurance",
    "conference budget", "working hours", "millions users",
    "fast growing", "fast paced",

    "strong proficiency", "strong knowledge", "strong understanding",
    "hands experience", "solid understanding", "proven experience",
    "experience working", "experience using", "experience with",
    "pipelines using", "pytest achieving", "achieving minimum",
    "manage", "managing", "ownership", "minimum coverage",
    "working experience", "hands experience", "years experience",
    "share resume", "mandatory skills", "added advantage", "job description",
    "resume", "analystlocation", "homebuilder job", "mandatory",

    "platform team", "pipeline experience", "feature engineering",
    "engineering team", "production environment", "related field",
    "data ingestion", "model monitoring", "full lifecycle",
    "sprint planning", "code reviews", "best practices", "impactful products",
    "technical grooming", "work closely", "data scientists", "scientists",
    "party apis", "third party", "backend experience", "senior engineer",
    "closely with", "engineering standards",
    "ai platform", "application development", "models directly",
    "platform team", "ml lifecycle", "full lifecycle", "data ingestion",
    "inference endpoints", "downstream services", "real time",
    "production monitoring", "low latency",
}


_STRUCTURAL_BIGRAM_WORDS = {
    "timely", "manner", "address", "channels", "complex",
    "new", "multiple", "high", "quality", "cross", "functional",
    "efficiently", "effectively", "proactive", "independently",
}


_LOWERCASE_TECH_TOOLS = {
    "python", "golang", "go", "rust", "ruby", "scala", "kotlin", "swift",
    "django", "flask", "fastapi", "react", "angular", "vue", "docker",
    "kubernetes", "terraform", "ansible", "kafka", "spark", "hadoop",
    "redis", "postgres", "postgresql", "mongodb", "mysql", "sqlite",
    "elasticsearch", "graphql", "grpc", "git", "linux", "agile", "scrum",
    "devops", "mlops", "microservices", "serverless", "prometheus",
    "grafana", "airflow", "dbt", "celery", "nginx", "jenkins", "helm",
    "istio", "pytorch", "tensorflow", "sklearn", "pandas", "numpy",
    "scipy", "matplotlib", "jupyter", "langchain", "huggingface",
    "openai", "pydantic", "alembic", "sqlalchemy", "mlflow", "dvc",
    "sagemaker", "databricks", "snowflake", "bigquery", "looker",
}


_SLASH_TECH_TERMS = {
    "ci/cd", "ml/ai", "ai/ml", "tcp/ip", "read/write", "ui/ux",
    "b2b/b2c", "saas/paas", "on/off",
}


class ATSAnalyzer:

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialised = False
        return cls._instance

    def __init__(self):
        if self._initialised:
            return
        self._init_models()
        self._initialised = True

    def _init_models(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[ATS] Device: {self.device}")

        self.doc_model = SentenceTransformer("./tiered_ats_model", device=self.device)
        self.doc_model.max_seq_length = 512

        self.kw_model = SentenceTransformer("all-MiniLM-L6-v2", device=self.device)
        self.kw_model.max_seq_length = 128

        self.kb_model = KeyBERT(model=self.kw_model)
        self.nlp      = spacy.load("en_core_web_sm")
        self.stop_words = set(stopwords.words("english"))

        print("[ATS] Models loaded successfully.")


    def encode_long_text(self, model: SentenceTransformer, text: str) -> torch.Tensor:
        tokenizer  = model.tokenizer
        all_tokens = tokenizer.encode(text, add_special_tokens=False)
        total      = len(all_tokens)

        max_content = model.max_seq_length - 2
        if total <= max_content:
            return model.encode(text, convert_to_tensor=True,
                                normalize_embeddings=True)

        overlap    = 50
        step       = max_content - overlap
        chunk_embs = []

        start = 0
        while start < total:
            end        = min(start + max_content, total)
            chunk_ids  = all_tokens[start:end]
            chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
            emb        = model.encode(chunk_text, convert_to_tensor=True,
                                      normalize_embeddings=True)
            chunk_embs.append(emb)
            if end == total:
                break
            start += step

        n_chunks = len(chunk_embs)
        if n_chunks > 1:
            print(f"[ATS] Chunked encoding: {total} tokens → {n_chunks} chunks")

        stacked = torch.stack(chunk_embs)          
        mean    = stacked.mean(dim=0)          
        return mean / mean.norm()                


    def clean_text(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)

        text = re.sub(r"\(cid:\d+\)", " ", text)
        text = re.sub(r"[•▪▸►▶◆◇✓✔✗✘·]", " ", text)

        text = re.sub(r"\S+@\S+\.\S+", " ", text)
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(
            r"\b(?:linkedin\.com/\S+|github\.com/\S+|bitbucket\.org/\S+)\b",
            " ",
            text,
            flags=re.I,
        )

        text = re.sub(r"(\+?\d[\d\s\-().]{7,}\d)", " ", text)
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"(?m)^\s*(page\s*)?\d{1,3}\s*$", "", text, flags=re.I)

        lines = []
        for ln in text.split("\n"):
            ln = re.sub(
                r"\b(?:linkedin\.com/\S+|github\.com/\S+)\b",
                " ",
                ln,
                flags=re.I,
            ).strip()
            if len(ln) > 2:
                lines.append(ln)

        return "\n".join(lines).strip()

    def segment_resume(self, text: str) -> Dict[str, str]:
        sections: Dict[str, list] = {k: [] for k in SECTION_PATTERNS}
        current_section = "experience"

        for line in text.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            probe = " ".join(stripped.split()[:6])
            detected_header: str | None = None
            for sec_name, pattern in SECTION_PATTERNS.items():
                if pattern.search(probe):
                    detected_header = sec_name
                    break
            if detected_header:
                current_section = detected_header
                remainder = SECTION_PATTERNS[current_section].sub("", stripped).strip()
                if len(remainder) > 3:
                    sections[current_section].append(remainder)
            else:
                sections[current_section].append(stripped)

        result = {
            k: " ".join(v).strip()
            for k, v in sections.items()
            if " ".join(v).strip()
        }
        if not result:
            print("[ATS] WARNING: No sections detected — using full text as 'experience'.")
            result = {"experience": text}
        return result


    def detect_role_profile(self, jd_text: str) -> Tuple[str, Dict[str, float]]:
        jd_lower = jd_text.lower()
        tech_score     = sum(1 for s in _TECH_SIGNALS     if s in jd_lower)
        business_score = sum(1 for s in _BUSINESS_SIGNALS if s in jd_lower)

        print(f"[ATS] Role signals: tech={tech_score}, business={business_score}")

        if tech_score >= 2 and tech_score >= business_score:
            domain = "tech"
        elif business_score >= 2 and business_score > tech_score:
            domain = "business"
        else:
            domain = "general"

        print(f"[ATS] Role profile: '{domain}'")
        return domain, WEIGHT_PROFILES[domain]

    def _ner_entity_spans(self, text: str) -> List[Tuple[int, int]]:
        doc = self.nlp(text)
        bad_labels = {"GPE", "ORG", "PERSON", "DATE", "CARDINAL", "ORDINAL", "MONEY"}
        return [
            (ent.start_char, ent.end_char)
            for ent in doc.ents
            if ent.label_ in bad_labels
        ]

    def _is_ner_entity(self,keyword: str,text: str,entity_spans: List[Tuple[int, int]],) -> bool:

        kw_lower   = keyword.lower()
        text_lower = text.lower()

        start = text_lower.find(kw_lower)
        if start != -1:
            end = start + len(kw_lower)
            if any(start < e_end and end > e_start for e_start, e_end in entity_spans):
                return True

        if len(kw_lower.split()) >= 2:
            for word in kw_lower.split():
                if len(word) <= 2:
                    continue
                word_start = text_lower.find(word)
                while word_start != -1:
                    word_end = word_start + len(word)
                    if any(word_start < e_end and word_end > e_start
                           for e_start, e_end in entity_spans):
                        return True
                    word_start = text_lower.find(word, word_start + 1)

        return False

    def _extract_tech_terms(self, text: str) -> List[str]:
        terms_no_ner:  set = set()   
        terms_camel:   set = set() 
        text_lower = text.lower()

        for match in re.findall(r"\b[A-Z][A-Z0-9]{1,9}\b", text):
            terms_no_ner.add(match.lower())

        for match in re.findall(r"\b[A-Za-z]{2,10}/[A-Za-z]{2,10}\b", text):
            if match.lower() in _SLASH_TECH_TERMS:
                terms_no_ner.add(match.lower())
        for match in re.findall(r"\b[A-Z][a-z]+/[A-Z][a-z]+\b", text):
            terms_no_ner.add(match.lower())

        for match in re.findall(r"\b[A-Z][a-z]{1,}[A-Z][a-zA-Z0-9]*\b", text):
            terms_camel.add(match.lower())

        for match in re.findall(r"\b[A-Za-z]{2,12}\.[jt]s\b", text, re.I):
            terms_no_ner.add(match.lower())

        for tool in _LOWERCASE_TECH_TOOLS:
            if re.search(r"\b" + re.escape(tool) + r"\b", text_lower):
                terms_no_ner.add(tool)

        entity_spans = self._ner_entity_spans(text)
        camel_filtered = {
            t for t in terms_camel
            if not self._is_ner_entity(t, text, entity_spans)
        }

        all_terms = terms_no_ner | camel_filtered

        return [
            t for t in all_terms
            if len(t) > 2
            and t not in self.stop_words
            and t not in _UNIVERSAL_STOPWORDS
        ]

    def extract_jd_keywords(self, jd_text: str) -> List[str]:
        tech_terms = self._extract_tech_terms(jd_text)

        word_count    = len(jd_text.split())
        dynamic_top_n = min(60, max(40, word_count // 8))

        raw_kws = self.kb_model.extract_keywords(
            jd_text,
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            use_mmr=True,
            diversity=0.60,
            top_n=dynamic_top_n,
        )

        entity_spans = self._ner_entity_spans(jd_text)
        jd_lower     = jd_text.lower()

        keybert_terms: List[str] = []
        for kw, score in raw_kws:
            kw_clean = kw.lower().strip()
            if score < 0.20:
                continue
            if len(kw_clean) <= 2:
                continue
            if kw_clean in _UNIVERSAL_STOPWORDS:
                continue
            kw_words = kw_clean.split()
            if len(kw_words) >= 2:
                if any(w in _STRUCTURAL_BIGRAM_WORDS for w in kw_words):
                    continue
            if self._is_ner_entity(kw_clean, jd_text, entity_spans):
                continue
            if len(kw_words) >= 2:
                if not re.search(r"\b" + re.escape(kw_clean) + r"\b", jd_lower):
                    continue
            keybert_terms.append(kw_clean)

        seen:   set       = set(tech_terms)
        merged: List[str] = list(tech_terms)
        for kw in keybert_terms:
            if kw not in seen:
                seen.add(kw)
                merged.append(kw)

        return merged


    def _exact_fuzzy_score(self, jd_kw: str, section_text: str) -> float:
        text_lower = section_text.lower()
        kw_lower   = jd_kw.lower()

        if re.search(r"\b" + re.escape(kw_lower) + r"\b", text_lower):
            return 1.0

        sig_words = [
            w for w in kw_lower.split()
            if len(w) > 2 and w not in self.stop_words
        ]
        if len(sig_words) >= 2:
            hits  = sum(1 for w in sig_words
                        if re.search(r"\b" + re.escape(w) + r"\b", text_lower))
            ratio = hits / len(sig_words)
            if ratio == 1.0:
                return 0.90
            if ratio >= 0.70:
                return 0.75

        return 0.0


    def get_weighted_keyword_score(self,resume_sections: Dict[str, str],job_kws:         List[str],weight_profile:  Dict[str, float],semantic_threshold: float = 0.55,exact_threshold:    float = 0.75,) -> Tuple[float, List[str], List[str]]:
        if not job_kws:
            return 0.0, [], []

        active_weights = {
            sec: w
            for sec, w in weight_profile.items()
            if sec in resume_sections and resume_sections[sec].strip()
        }
        if not active_weights:
            print("[ATS] WARNING: No profile sections matched — using equal weights.")
            active_weights = {
                sec: 1.0
                for sec in resume_sections
                if resume_sections[sec].strip()
            }
        if sum(active_weights.values()) == 0:
            return 0.0, [], list(job_kws)

        job_emb    = self.kw_model.encode(
            job_kws, convert_to_tensor=True, normalize_embeddings=True
        )
        best_score = np.zeros(len(job_kws))

        for sec_name, content in resume_sections.items():
            if not content.strip():
                continue

            exact_scores = np.array(
                [self._exact_fuzzy_score(kw, content) for kw in job_kws]
            )

            res_kws_raw = self.kb_model.extract_keywords(
                content, keyphrase_ngram_range=(1, 2), top_n=35
            )
            if res_kws_raw:
                res_emb = self.kw_model.encode(
                    [k[0] for k in res_kws_raw], convert_to_tensor=True
                )
                sim_matrix      = util.cos_sim(job_emb, res_emb)
                semantic_scores = torch.max(sim_matrix, dim=1).values.cpu().numpy()
            else:
                semantic_scores = np.zeros(len(job_kws))

            combined   = np.maximum(exact_scores, semantic_scores)
            best_score = np.maximum(best_score, combined)

        match_threshold = min(exact_threshold, semantic_threshold)
        matched_mask    = best_score >= match_threshold
        kw_score        = float(matched_mask.sum() / len(job_kws))

        matched_kws   = [kw for kw, m in zip(job_kws, matched_mask) if m]

        NOISE_GATE = 0.10

        missing_pairs = [
            (kw, s)
            for kw, s, m in zip(job_kws, best_score, matched_mask)
            if not m and s >= NOISE_GATE  
        ]
        missing_kws = [kw for kw, _ in sorted(missing_pairs, key=lambda x: x[1])]

        return kw_score, matched_kws, missing_kws


    def calculate_sigmoid_score(self, raw_score: float) -> float:
        return float(1 / (1 + np.exp(-5 * (raw_score - 0.45))))


    def analyze(self, resume_text: str, jd_text: str) -> Dict[str, Any]:
        clean_res = self.clean_text(resume_text)

        sections = self.segment_resume(clean_res)
        print(f"[ATS] Sections: {list(sections.keys())}")

        role_profile, weight_profile = self.detect_role_profile(jd_text)

        jd_emb       = self.encode_long_text(self.doc_model, jd_text)
        res_emb      = self.encode_long_text(self.doc_model, clean_res)
        semantic_sim = float(util.cos_sim(res_emb, jd_emb).item())
        print(f"[ATS] Semantic similarity: {semantic_sim:.4f}")

        jd_keywords = self.extract_jd_keywords(jd_text)
        print(f"[ATS] JD keywords ({len(jd_keywords)}): {jd_keywords}")

        kw_score, matched_kws, missing_kws = self.get_weighted_keyword_score(
            sections, jd_keywords, weight_profile,
            semantic_threshold=0.55, exact_threshold=0.75,
        )
        print(f"[ATS] Keyword score: {kw_score:.4f}")
        print(f"[ATS] Matched ({len(matched_kws)}): {matched_kws}")
        print(f"[ATS] Missing ({len(missing_kws)}): {missing_kws}")

        blended_raw = (semantic_sim * 0.40) + (kw_score * 0.60)
        final_score = round(self.calculate_sigmoid_score(blended_raw) * 100, 2)
        print(f"[ATS] Blended raw: {blended_raw:.4f} → Final score: {final_score}%")

        return {
            "ats_score":           final_score,
            "verdict": (
                "Strong"   if final_score > 70 else
                "Moderate" if final_score > 45 else
                "Weak"
            ),
            "role_profile":        role_profile,
            "semantic_alignment":  round(semantic_sim * 100, 2),
            "keyword_fulfillment": round(kw_score * 100, 2),
            "identified_sections": list(sections.keys()),
            "matched_keywords":    matched_kws,
            "missing_keywords":    missing_kws,
        }


def _print_results(label: str, r: Dict[str, Any]) -> None:
    SEP = "=" * 58
    print(f"\n{SEP}\n  {label}\n{SEP}")
    print(f"  ATS Score           : {r['ats_score']}%")
    print(f"  Verdict             : {r['verdict']}")
    print(f"  Role Profile        : {r['role_profile']}")
    print(f"  Semantic Alignment  : {r['semantic_alignment']}%")
    print(f"  Keyword Fulfillment : {r['keyword_fulfillment']}%")
    print(f"  Sections Detected   : {r['identified_sections']}")
    print(f"  Matched Keywords    : {r['matched_keywords']}")
    print(f"  Missing Keywords    : {r['missing_keywords']}")
    print(SEP)
