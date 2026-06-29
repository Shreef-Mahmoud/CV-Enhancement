from __future__ import annotations

import numpy as np
from sentence_transformers import util
from typing import TYPE_CHECKING
from urllib.parse import quote_plus

if TYPE_CHECKING:
    from ats_analyzer_chunksv2 import ATSAnalyzer


def _job_search_urls(title: str) -> dict[str, str]:
    q = quote_plus(title)
    return {
        "wuzzuf":   f"https://wuzzuf.net/search/jobs/?q={q}&l={quote_plus('Egypt')}",
        "linkedin": f"https://www.linkedin.com/jobs/search/?keywords={q}&location={quote_plus('Egypt')}",
        "indeed":   f"https://eg.indeed.com/jobs?q={q}&l={quote_plus('Egypt')}",
    }

_FRAGMENT_PREFIXES: tuple[str, ...] = (
    "design multi",
    "work closely",
    "build and",
    "maintain and",
    "improve and",
    "develop and",
    "manage and",
    "deploy and",
    "integrate and",
    "support and",
    "create and",
    "implement and",
    "write and",
    "test and",
    "review and",
    "deliver and",
    "own the",
    "translate ",
    "communicate ",
)

_FRAGMENT_EXACT: frozenset[str] = frozenset({
    "build", "maintain", "improve", "deploy",
    "design", "develop", "manage", "integrate",
    "support", "deliver", "implement", "write",
    "testing", "monitoring", "ownership",
})

_ACRONYM_MAP: dict[str, str] = {
    "aws":        "AWS",
    "gcp":        "GCP",
    "eks":        "EKS",
    "aks":        "AKS",
    "gke":        "GKE",
    "iam":        "IAM",
    "iac":        "IaC",
    "ec2":        "EC2",
    "s3":         "S3",
    "ci/cd":      "CI/CD",
    "sre":        "SRE",
    "mlops":      "MLOps",
    "devops":     "DevOps",
    "devsecops":  "DevSecOps",
    "argocd":     "ArgoCD",
    "siem":       "SIEM",
    "sql":        "SQL",
    "nosql":      "NoSQL",
    "etl":        "ETL",
    "elt":        "ELT",
    "api":        "API",
    "apis":       "APIs",
    "rest":       "REST",
    "grpc":       "gRPC",
    "graphql":    "GraphQL",
    "ci":         "CI",
    "cd":         "CD",
    "tcp/ip":     "TCP/IP",
    "ui/ux":      "UI/UX",
    "dei":        "DEI",
    "roi":        "ROI",
    "lms":        "LMS",
    "hris":       "HRIS",
    "ats":        "ATS",
}

_TITLE_CASE_TOOLS: frozenset[str] = frozenset({
    "python", "golang", "go", "rust", "ruby", "scala", "kotlin", "swift",
    "django", "flask", "fastapi", "react", "angular", "vue", "docker",
    "kubernetes", "terraform", "ansible", "kafka", "spark", "hadoop",
    "redis", "postgres", "postgresql", "mongodb", "mysql", "sqlite",
    "elasticsearch", "git", "linux", "agile", "scrum", "prometheus",
    "grafana", "airflow", "dbt", "celery", "nginx", "jenkins", "helm",
    "istio", "pytorch", "tensorflow", "pandas", "numpy", "scipy",
    "jupyter", "langchain", "huggingface", "openai", "pydantic",
    "mlflow", "sagemaker", "databricks", "snowflake", "bigquery",
    "looker", "solidity", "typescript", "javascript", "firebase",
    "retrofit", "playwright", "selenium", "cypress",
})


def _clean_keywords(keywords: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen:    set[str]  = set()

    for kw in keywords:
        kw_lower = kw.strip().lower()

        if kw_lower in _FRAGMENT_EXACT:
            continue
        if any(kw_lower.startswith(prefix) for prefix in _FRAGMENT_PREFIXES):
            continue

        if kw_lower in _ACRONYM_MAP:
            display = _ACRONYM_MAP[kw_lower]
        else:
            tokens = kw_lower.split()
            normalised_tokens: list[str] = []
            for tok in tokens:
                if tok in _ACRONYM_MAP:
                    normalised_tokens.append(_ACRONYM_MAP[tok])
                elif tok in _TITLE_CASE_TOOLS:
                    normalised_tokens.append(tok.title())
                else:
                    normalised_tokens.append(tok.title())
            display = " ".join(normalised_tokens)

        dedup_key = display.lower()
        if dedup_key not in seen:
            seen.add(dedup_key)
            cleaned.append(display)

    return cleaned


ALTERNATIVE_JD_CATALOGUE: list[tuple[str, str]] = [
    (
        "Backend Python Engineer",
        """
        Backend Python Engineer — Mid / Senior
        Build and maintain Python microservices and REST APIs using Django or
        FastAPI.  PostgreSQL, Redis, Celery, Docker, Kubernetes, AWS (EC2, S3,
        Lambda).  CI/CD with GitHub Actions or Jenkins.  pytest, coverage ≥ 80%.
        Agile / Scrum environment.
        Requirements: Python, Django or FastAPI, PostgreSQL, Redis, Docker,
        Kubernetes, AWS, REST APIs, Git, pytest.
        Nice to have: Kafka, Elasticsearch, GraphQL.
        """,
    ),
    (
        "Full-Stack JavaScript Engineer",
        """
        Full-Stack Engineer — React + Node.js
        React / Next.js frontend, Node.js / Express backend, TypeScript
        throughout.  PostgreSQL or MongoDB.  REST and GraphQL APIs.
        Docker, AWS (EC2, S3, CloudFront), GitHub Actions.
        Requirements: React, TypeScript, Node.js, PostgreSQL or MongoDB,
        GraphQL, REST, Docker, Git, Agile.
        Nice to have: Redis, Elasticsearch, AWS Lambda.
        """,
    ),
    (
        "Data Engineer",
        """
        Data Engineer
        Design and maintain ETL / ELT pipelines.  Spark, Airflow, dbt,
        Kafka, Hadoop.  Python scripting for pipeline orchestration.
        Snowflake or BigQuery data warehouse.  AWS (S3, Glue, EMR) or GCP.
        SQL mastery.  dbt models, data quality checks.
        Requirements: Python, SQL, Spark, Airflow, Kafka, Snowflake or
        BigQuery, AWS or GCP, Docker, Git.
        Nice to have: dbt, Hadoop, Databricks, Terraform.
        """,
    ),
    (
        "Machine Learning Engineer",
        """
        ML Engineer
        Train, evaluate, and deploy ML models (scikit-learn, PyTorch, or
        TensorFlow).  MLflow or DVC experiment tracking.  REST inference
        endpoints (FastAPI / Flask).  Docker, Kubernetes.  AWS SageMaker
        or GCP Vertex AI.  Feature engineering, model monitoring.
        Requirements: Python, PyTorch or TensorFlow, scikit-learn, MLflow,
        FastAPI, Docker, Kubernetes, AWS or GCP, SQL, Git.
        Nice to have: LangChain, HuggingFace, Spark, Airflow.
        """,
    ),
    (
        "DevOps / Platform Engineer",
        """
        DevOps / Platform Engineer
        Maintain and improve CI/CD pipelines (GitHub Actions, Jenkins,
        GitLab CI).  Kubernetes (EKS / GKE), Terraform, Helm, Ansible.
        AWS or GCP infrastructure.  Prometheus, Grafana, PagerDuty
        monitoring.  Linux systems administration.  Docker.
        Requirements: Docker, Kubernetes, Terraform, Helm, AWS or GCP,
        CI/CD, Linux, Python or Bash, Git, Prometheus.
        Nice to have: Ansible, Pulumi, Istio, ArgoCD.
        """,
    ),
    (
        "Frontend React Developer",
        """
        Frontend React Developer
        Build pixel-perfect, accessible React / Next.js UIs in TypeScript.
        Tailwind CSS, SCSS.  Jest, React Testing Library.  REST and GraphQL
        consumption.  GitHub Actions CI.  Agile sprints, design-system
        ownership.
        Requirements: React, TypeScript, Next.js, Jest, REST APIs, Git,
        Agile, HTML, CSS, JavaScript.
        Nice to have: GraphQL, Storybook, Playwright, Redux.
        """,
    ),
    (
        "Cloud Solutions Architect",
        """
        Cloud Solutions Architect
        Design multi-region, highly available cloud architectures on AWS
        or Azure.  IaC with Terraform or Pulumi.  Kubernetes (EKS / AKS),
        serverless (Lambda / Functions).  Networking, IAM, cost optimisation.
        Translate business requirements into technical architecture.
        Requirements: AWS or Azure, Terraform, Kubernetes, Docker,
        Networking, IAM, Python or Go, Git.
        Nice to have: GCP, Pulumi, FinOps, Istio.
        """,
    ),
    (
        "Site Reliability Engineer (SRE)",
        """
        Site Reliability Engineer
        Improve reliability, performance, and scalability of production
        services.  SLO/SLI/error-budget ownership.  Kubernetes, Docker,
        Helm.  Prometheus, Grafana, Loki, PagerDuty.  Python or Go for
        automation and tooling.  On-call rotation.
        Requirements: Kubernetes, Docker, Prometheus, Grafana, Python or
        Go, Linux, CI/CD, AWS or GCP, Git.
        Nice to have: Terraform, Chaos Engineering, Jaeger, OpenTelemetry.
        """,
    ),
    (
        "Data Scientist",
        """
        Data Scientist
        End-to-end ML lifecycle: data wrangling, EDA, model development,
        A/B testing, stakeholder reporting.  Python (pandas, NumPy, scipy,
        scikit-learn, PyTorch or TensorFlow).  SQL.  Jupyter, MLflow.
        Communicate findings to non-technical audiences.
        Requirements: Python, pandas, scikit-learn, SQL, Jupyter, MLflow,
        statistics, data visualisation (matplotlib or Plotly).
        Nice to have: Spark, Airflow, AWS or GCP, Docker.
        """,
    ),
    (
        "Cybersecurity / Security Engineer",
        """
        Security Engineer
        Threat modelling, vulnerability management, penetration testing,
        SIEM tuning.  AWS / Azure security posture (IAM, GuardDuty,
        Security Hub).  Python scripting for detection rules.
        Zero-trust network design.  Compliance (SOC 2, ISO 27001).
        Requirements: AWS or Azure security, IAM, Python, Linux,
        SIEM (Splunk or Elastic), vulnerability scanning, Git.
        Nice to have: Terraform, Kubernetes, Penetration Testing, CISSP.
        """,
    ),
    (
        "Android / Mobile Developer (Kotlin)",
        """
        Android Engineer
        Native Android apps in Kotlin.  Jetpack Compose, MVVM / MVI
        architecture.  Retrofit, Room, Coroutines, Flow.  Firebase,
        REST and GraphQL APIs.  CI/CD (Bitrise or GitHub Actions).
        Unit testing (JUnit, Mockito).
        Requirements: Kotlin, Jetpack Compose, MVVM, Retrofit, Coroutines,
        Room, Firebase, REST, Git, JUnit.
        Nice to have: Kotlin Multiplatform, GraphQL, Fastlane.
        """,
    ),
    (
        "iOS Developer (Swift)",
        """
        iOS Engineer
        Native iOS apps in Swift.  SwiftUI and UIKit.  MVVM / Coordinator
        pattern.  Combine, async / await.  REST and GraphQL APIs.
        Core Data, Firebase.  TestFlight, App Store deployment.
        Requirements: Swift, SwiftUI, UIKit, MVVM, Combine, REST,
        Core Data, Git, XCTest.
        Nice to have: Kotlin Multiplatform, GraphQL, React Native.
        """,
    ),
    (
        "Technical Product Manager (Engineering Focus)",
        """
        Technical Product Manager
        Own the product roadmap for a developer-facing platform.  Write
        detailed PRDs and user stories.  Work closely with engineering
        (Agile / Scrum).  SQL for data analysis.  API literacy — REST,
        GraphQL.  Prioritisation frameworks (RICE, MoSCoW).
        Requirements: Agile, Scrum, SQL, REST APIs, Jira, product roadmap,
        stakeholder management, data analysis, Git awareness.
        Nice to have: Python scripting, Amplitude, Mixpanel, A/B testing.
        """,
    ),
    (
        "QA / Automation Engineer",
        """
        QA Automation Engineer
        Design and maintain automated test suites (pytest, Selenium,
        Playwright, or Cypress).  API testing (Postman, pytest + requests).
        CI integration (GitHub Actions or Jenkins).  Performance testing
        (k6 or Locust).  Docker for test environments.
        Requirements: Python or JavaScript, pytest or Cypress, Selenium
        or Playwright, API testing, CI/CD, Docker, Git, Agile.
        Nice to have: k6, Locust, BDD (Gherkin), TestRail.
        """,
    ),
    (
        "Blockchain / Web3 Engineer",
        """
        Blockchain Engineer
        Smart contracts in Solidity (EVM chains).  Hardhat / Foundry.
        Web3.py or ethers.js.  IPFS, The Graph.  DeFi protocol design.
        Security auditing basics.  Node.js or Python backend.
        Requirements: Solidity, Hardhat or Foundry, Web3.py or ethers.js,
        JavaScript or Python, Git, REST APIs.
        Nice to have: Rust (Solana), IPFS, ZK-SNARKs, TypeScript.
        """,
    ),
]

BUSINESS_JD_CATALOGUE: list[tuple[str, str]] = [
    (
        "HR Operations / Talent Acquisition Lead",
        """
        HR Operations / Talent Acquisition Lead
        Own full-cycle recruiting: sourcing, screening, interview
        coordination, offer negotiation.  Manage HRIS / ATS platforms
        (Workday, Greenhouse, or SuccessFactors).  Onboarding and offboarding
        workflows.  Employee relations and policy compliance.  Headcount
        planning with hiring managers.  Employer branding initiatives.
        Requirements: full-cycle recruiting, ATS / HRIS systems, onboarding,
        employee relations, offer negotiation, compliance, stakeholder
        management, interviewing.
        Nice to have: Workday, Greenhouse, LinkedIn Recruiter, DEI sourcing.
        """,
    ),
    (
        "HR Analytics Specialist",
        """
        HR Analytics Specialist
        Build workforce dashboards (headcount, attrition, time-to-hire,
        engagement).  Excel / Google Sheets modelling, SQL queries against
        HRIS data, Power BI or Tableau reporting.  Compensation benchmarking
        and pay-equity analysis.  Survey design and people-analytics
        storytelling for leadership.
        Requirements: Excel, SQL, Power BI or Tableau, HRIS reporting,
        attrition / retention analysis, data visualisation, stakeholder
        presentations.
        Nice to have: Python or R for analytics, Workday Reporting, surveys.
        """,
    ),
    (
        "Corporate Trainer / L&D Manager",
        """
        Corporate Trainer / Learning & Development Manager
        Design and deliver onboarding, leadership, and skills-based training
        programs.  Needs assessment, curriculum design, LMS administration
        (Cornerstone, Docebo, or Workday Learning).  Facilitate workshops and
        measure training ROI / completion rates.  Coaching and performance
        management support.
        Requirements: curriculum design, LMS administration, facilitation,
        needs assessment, training ROI measurement, instructional design,
        stakeholder management.
        Nice to have: e-learning authoring tools (Articulate, Captivate),
        coaching certification, adult learning theory.
        """,
    ),
    (
        "Operations Manager / Project Manager",
        """
        Operations Manager / Project Manager
        Own end-to-end project delivery: scoping, scheduling, budget
        tracking, risk management.  Cross-functional stakeholder
        coordination.  Process improvement and SOP documentation.  Vendor
        management and KPI reporting.  Tools: Excel, Jira or Asana, MS
        Project, Power BI.
        Requirements: project planning, stakeholder management, budget
        tracking, process improvement, risk management, KPI reporting,
        Excel, Jira or Asana.
        Nice to have: Six Sigma / Lean, PMP certification, vendor management.
        """,
    ),
    (
        "Marketing / Brand Manager",
        """
        Marketing / Brand Manager
        Own brand strategy, campaign planning, and go-to-market execution.
        Cross-channel marketing (social, email, paid media).  Budget
        ownership and campaign performance reporting (Google Analytics,
        HubSpot).  Stakeholder and agency management.  Market research and
        competitive analysis.
        Requirements: campaign planning, brand strategy, marketing
        analytics, budget management, stakeholder management, Google
        Analytics or HubSpot, content strategy.
        Nice to have: SEO, paid media (Google Ads, Meta Ads), CRM tools.
        """,
    ),
    (
        "Customer Success / Account Manager",
        """
        Customer Success Manager / Account Manager
        Own post-sale client relationships, onboarding, renewals, and
        upsell.  Track health scores and churn risk in CRM (Salesforce or
        HubSpot).  Conduct quarterly business reviews.  Cross-functional
        liaison between client, product, and support teams.
        Requirements: client relationship management, CRM (Salesforce or
        HubSpot), renewals and retention, onboarding, stakeholder
        communication, account planning.
        Nice to have: upsell / cross-sell strategy, NPS / CSAT analysis.
        """,
    ),
]

_TECH_SIGNALS: frozenset[str] = frozenset({
    "python", "java", "javascript", "typescript", "kubernetes", "docker",
    "aws", "azure", "gcp", "api", "sql", "git", "ci/cd", "react", "node",
    "django", "flask", "fastapi", "terraform", "linux", "microservices",
    "machine learning", "pytorch", "tensorflow", "rest api", "backend",
    "frontend", "full-stack", "cloud architecture", "devops", "kotlin",
    "swift", "solidity", "data pipeline", "etl", "spark", "kafka",
    "software engineer", "software developer", "qa automation",
})

_BUSINESS_SIGNALS: frozenset[str] = frozenset({
    "human resources", "talent acquisition", "recruiting", "recruitment",
    "onboarding", "employee relations", "hris", "ats system", "payroll",
    "compensation", "benefits administration", "performance management",
    "learning and development", "l&d", "training program", "curriculum",
    "instructional design", "lms", "facilitation", "coaching",
    "operations manager", "project manager", "project management",
    "stakeholder management", "vendor management", "process improvement",
    "kpi reporting", "budget tracking", "brand strategy", "campaign",
    "marketing strategy", "customer success", "account management",
    "client relationship", "crm", "hr analytics", "workforce planning",
    "attrition", "headcount", "employer branding", "succession planning",
})

def classify_resume_domain(resume_text: str) -> str:
    text_lower = resume_text.lower()

    tech_hits = sum(1 for sig in _TECH_SIGNALS if sig in text_lower)
    business_hits = sum(1 for sig in _BUSINESS_SIGNALS if sig in text_lower)

    if tech_hits == 0 and business_hits == 0:
        return "mixed"

    if business_hits > tech_hits * 1.5:
        return "business"
    if tech_hits > business_hits * 1.5:
        return "tech"
    return "mixed"


def _score_resume_against_jd(resume_text: str,jd_text:     str,analyzer, ) -> tuple[float, list[str], list[str]]:
    clean_res = analyzer.clean_text(resume_text)

    jd_emb  = analyzer.encode_long_text(analyzer.doc_model, jd_text)
    res_emb = analyzer.encode_long_text(analyzer.doc_model, clean_res)
    semantic_sim = float(util.cos_sim(res_emb, jd_emb).item())

    jd_keywords = analyzer.extract_jd_keywords(jd_text)
    if not jd_keywords:
        return 0.0, [], []

    flat_profile = {"experience": 1.0}   
    sections = {"experience": clean_res}

    kw_score, matched_kws, missing_kws = analyzer.get_weighted_keyword_score(
        sections, jd_keywords, flat_profile,
        semantic_threshold=0.55, exact_threshold=0.75,
    )

    blended_raw = (semantic_sim * 0.40) + (kw_score * 0.60)
    final_score = round(analyzer.calculate_sigmoid_score(blended_raw) * 100, 2)

    clean_matched = _clean_keywords(matched_kws)[:8]
    clean_missing = _clean_keywords(missing_kws)[:5]

    return final_score, clean_matched, clean_missing


_MIN_QUALIFYING_THRESHOLD: float = 35.0


def find_alternative_jobs(resume_text:       str,primary_ats_score: float,analyzer,                      top_n:             int = 9,catalogue:         list[tuple[str, str]] | None = None,) -> list[dict]:
    if catalogue is None:
        domain = classify_resume_domain(resume_text)
        if domain == "tech":
            catalogue = ALTERNATIVE_JD_CATALOGUE
        elif domain == "business":
            catalogue = BUSINESS_JD_CATALOGUE
        else:
            catalogue = ALTERNATIVE_JD_CATALOGUE + BUSINESS_JD_CATALOGUE

    results: list[dict] = []

    for title, jd_text in catalogue:
        try:
            score, matched, missing = _score_resume_against_jd(
                resume_text, jd_text, analyzer
            )
        except Exception:
            continue 

        verdict = (
            "Strong"   if score > 70 else
            "Moderate" if score > 45 else
            "Weak"
        )

        results.append({
            "title":     title,
            "ats_score": score,
            "delta":     round(score - primary_ats_score, 1),
            "verdict":   verdict,
            "matched":   matched,
            "missing":   missing,
            "urls":      _job_search_urls(title), 
            "jd_text":   jd_text.strip(),
        })

    results.sort(key=lambda x: x["ats_score"], reverse=True)
    top_results = results[:top_n]

    if not top_results or top_results[0]["ats_score"] < _MIN_QUALIFYING_THRESHOLD:
        return [{
            "title":     "No Strong Adjacent Matches Found",
            "ats_score": top_results[0]["ats_score"] if top_results else 0.0,
            "delta":     round(
                (top_results[0]["ats_score"] if top_results else 0.0) - primary_ats_score, 1
            ),
            "verdict":   "Weak",
            "matched":   [],
            "missing":   [],
            "urls":      {},
            "jd_text":   "",
        }]

    return top_results


def format_alternatives_report(alternatives: list[dict], primary_ats_score: float) -> str:
    if not alternatives:
        return ""

    lines: list[str] = []
    SEP = "=" * 68
    total_catalogue_size = len(ALTERNATIVE_JD_CATALOGUE) + len(BUSINESS_JD_CATALOGUE)

    if len(alternatives) == 1 and alternatives[0]["title"] == "No Strong Adjacent Matches Found":
        lines.append(SEP)
        lines.append("  ALTERNATIVE JOB RECOMMENDATIONS")
        lines.append(f"  (Based on your resume vs. {total_catalogue_size} curated job profiles)")
        lines.append(f"  Primary ATS Score: {primary_ats_score}%")
        lines.append(SEP)
        lines.append("")
        lines.append("  No highly compatible adjacent career pivots were found")
        lines.append("  in the current database for this resume profile.")
        lines.append("")
        lines.append(
            "  TIP: Focus on closing the skill gaps for your primary target\n"
            "       role in the Career Roadmap tab — the curated database\n"
            "       doesn't yet contain a strong adjacent match for your\n"
            "       current background."
        )
        lines.append(SEP)
        lines.append("")
        return "\n".join(lines)

    lines.append(SEP)
    lines.append("  ALTERNATIVE JOB RECOMMENDATIONS")
    lines.append(f"  (Based on your resume vs. {total_catalogue_size} curated job profiles)")
    lines.append(f"  Primary ATS Score: {primary_ats_score}%")
    lines.append(SEP)
    lines.append("")

    for rank, alt in enumerate(alternatives, 1):
        delta_sign = "+" if alt["delta"] >= 0 else ""
        delta_str  = f"{delta_sign}{alt['delta']}%"
        verdict_icon = (
            "Strong"   if alt["verdict"] == "Strong"   else
            "Moderate" if alt["verdict"] == "Moderate" else
            "Weak"
        )

        lines.append(f"  #{rank}  {alt['title']}")
        lines.append(
            f"      ATS Score : {alt['ats_score']}%  [{verdict_icon}]  "
            f"(vs. primary: {delta_str})"
        )

        if alt["matched"]:
            lines.append(f"      Matched  : {', '.join(alt['matched'])}")
        if alt["missing"]:
            lines.append(f"      Gaps     : {', '.join(alt['missing'])}")

        urls = alt.get("urls") or {}
        if urls:
            lines.append(
                f"      🔗 Wuzzuf: {urls.get('wuzzuf', '')}   "
                f"LinkedIn: {urls.get('linkedin', '')}   "
                f"Indeed: {urls.get('indeed', '')}"
            )

        lines.append("")

    lines.append(SEP)

    best_score = alternatives[0]["ats_score"] if alternatives else 0.0

    if best_score < 40.0:
        tip = (
            "\n  TIP: Your match scores across these roles are low. "
            "We highly recommend focusing on foundational skills outlined "
            "in the Career Roadmap tab before pivoting roles."
        )
    else:
        tip = (
            "\n  TIP: Click on the Career Roadmap tab to see your skill-gap\n"
            "       plan for the primary job, or consider targeting one of the\n"
            "       alternative roles above if they align with your interests."
        )

    lines.append(tip)
    lines.append(SEP)
    lines.append("")

    return "\n".join(lines)