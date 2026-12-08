"""Generate a realistic, synthetic job-postings CSV for JobPilot.

Why synthetic instead of scraped:
  * Scraped postings carry licensing and PII problems and go stale quickly.
  * A deterministic generator (fixed seed) gives every developer and every CI run
    the same dataset, so search tests and demo conversations are reproducible.

Realism choices (so search, filters and ranking behave like they would on real data):
  * Salary bands per level and currency are calibrated against public 2026 salary
    guides (India: product companies / GCCs; US, UK, EU, Singapore: base salary),
    then adjusted by company tier and role family.
  * About 15% of postings hide the salary, remote postings have no city, and a few
    rows contain the kind of noise real exports have (stray whitespace, inconsistent
    skill casing, duplicate skills, company-name casing). The seed script must clean these.
  * Internship pay is given per month (``salary_period=month``), as job boards show it;
    the seed script normalises everything to annual amounts.

All companies are fictional and use the reserved ``.example`` TLD, so no row can be
mistaken for a real posting.

Usage:
    python scripts/generate_jobs_csv.py --rows 400 --seed 42 --out data/jobs.csv
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

CSV_COLUMNS: list[str] = [
    "external_id",
    "title",
    "company_name",
    "company_industry",
    "company_size",
    "company_website",
    "location_city",
    "location_country",
    "work_mode",
    "employment_type",
    "experience_level",
    "min_experience_years",
    "max_experience_years",
    "salary_min",
    "salary_max",
    "salary_currency",
    "salary_period",
    "skills",
    "description",
    "posted_at",
    "apply_url",
]

# Postings are dated relative to a fixed anchor so the file is identical on every run.
ANCHOR_DATE = datetime(2026, 12, 1, tzinfo=UTC)
MAX_POSTING_AGE_DAYS = 60


# --------------------------------------------------------------------------- companies


@dataclass(frozen=True)
class Company:
    name: str
    industry: str
    size: str
    tier: str  # one of TIER_MULTIPLIER's keys
    blurb: str


TIER_MULTIPLIER: dict[str, float] = {
    "big": 1.25,  # large product companies and global capability centres (GCCs)
    "product": 1.0,
    "startup": 0.9,
    "services": 0.55,  # IT services firms pay well below product companies
}

COMPANIES: list[Company] = [
    Company(
        "Nimbusforge",
        "Cloud Infrastructure",
        "1001-5000",
        "product",
        "that runs managed Kubernetes and serverless platforms for mid-size engineering teams",
    ),
    Company(
        "Ferncrest Analytics",
        "Data & Analytics",
        "201-500",
        "product",
        "that helps retailers forecast demand from point-of-sale and weather data",
    ),
    Company(
        "Kitepay",
        "Fintech",
        "501-1000",
        "product",
        "that processes UPI and card payments for over 200,000 small merchants",
    ),
    Company(
        "Orbitline Logistics",
        "Logistics",
        "1001-5000",
        "product",
        "that plans and tracks freight across 40 countries in real time",
    ),
    Company(
        "Quillstack",
        "Developer Tools",
        "51-200",
        "startup",
        "building a code-review assistant used by 3,000 engineering teams",
    ),
    Company(
        "Saffronleaf Health",
        "Healthtech",
        "201-500",
        "startup",
        "that connects patients with specialists through tele-consultations",
    ),
    Company(
        "BrightLedger",
        "Fintech",
        "1001-5000",
        "product",
        "that offers accounting and payroll software to growing businesses",
    ),
    Company(
        "Tidewater AI",
        "Artificial Intelligence",
        "51-200",
        "startup",
        "building LLM-powered agents for customer support teams",
    ),
    Company(
        "Marigold Commerce",
        "E-commerce",
        "5001-10000",
        "big",
        "running one of the largest online marketplaces for fashion and home goods",
    ),
    Company(
        "Pinecove Software Services",
        "IT Services",
        "10001+",
        "services",
        "delivering software engineering and cloud migration projects for global enterprises",
    ),
    Company(
        "Helix Atlas",
        "Biotech Software",
        "201-500",
        "product",
        "whose platform helps labs analyse genomic data at scale",
    ),
    Company(
        "Copperline Mobility",
        "Mobility",
        "1001-5000",
        "product",
        "operating ride-hailing and electric bike-sharing in 30 cities",
    ),
    Company(
        "Lumenwise Learning",
        "Edtech",
        "501-1000",
        "product",
        "offering live and self-paced courses to over a million learners",
    ),
    Company(
        "Northbeam Security",
        "Cybersecurity",
        "201-500",
        "product",
        "that detects and responds to cloud security threats",
    ),
    Company(
        "Vantafield Systems",
        "Enterprise SaaS",
        "5001-10000",
        "big",
        "whose CRM and workflow suite is used by Fortune 500 companies",
    ),
    Company(
        "Riverstone Insurtech",
        "Insurtech",
        "501-1000",
        "product",
        "that prices and sells health and motor insurance online",
    ),
    Company(
        "Zephyrgrid Energy",
        "Climate Tech",
        "51-200",
        "startup",
        "that optimises rooftop solar and battery storage with machine learning",
    ),
    Company(
        "Cobaltbay Consulting",
        "IT Services",
        "10001+",
        "services",
        "providing digital transformation and managed services to banks and insurers",
    ),
    Company(
        "Wrenbridge Talent",
        "HR Tech",
        "201-500",
        "startup",
        "building hiring software for high-volume recruiting",
    ),
    Company(
        "Ambergate Games",
        "Gaming",
        "201-500",
        "product",
        "that publishes mobile strategy games played by 20 million people",
    ),
    Company(
        "Glasswing Media",
        "Media & Streaming",
        "1001-5000",
        "product",
        "running a video streaming service with regional-language content",
    ),
    Company(
        "Kestrel Robotics",
        "Robotics",
        "51-200",
        "startup",
        "building autonomous mobile robots for warehouses",
    ),
    Company(
        "Monsoonpay",
        "Fintech",
        "201-500",
        "startup",
        "offering credit lines and buy-now-pay-later to young professionals",
    ),
    Company(
        "Indigo Harbor Retail",
        "Retail Tech",
        "5001-10000",
        "big",
        "running omnichannel retail for 1,200 stores",
    ),
    Company(
        "Paralune Labs",
        "Artificial Intelligence",
        "51-200",
        "startup",
        "researching and shipping small, efficient language models",
    ),
    Company(
        "Silverpine Data",
        "Data Infrastructure",
        "201-500",
        "product",
        "building a real-time analytics database",
    ),
    Company(
        "Cedarpoint Cloud",
        "Cloud Services",
        "1001-5000",
        "product",
        "providing managed databases and object storage",
    ),
    Company(
        "Tarabyte Technologies",
        "IT Services",
        "10001+",
        "services",
        "offering application development and testing services worldwide",
    ),
    Company(
        "Bluequarry Health",
        "Healthtech",
        "1001-5000",
        "product",
        "whose hospital-management software runs in 900 hospitals",
    ),
    Company(
        "Halcyon Freight", "Logistics", "201-500", "startup", "that digitises trucking for small fleet owners"
    ),
    Company(
        "Openmeadow Travel",
        "Travel Tech",
        "501-1000",
        "product",
        "that helps travellers book flights, hotels and trains in one app",
    ),
    Company(
        "Latchkey Labs", "Developer Tools", "11-50", "startup", "building an open-source secrets manager"
    ),
    Company(
        "Sunspire Analytics",
        "Data & Analytics",
        "51-200",
        "startup",
        "that turns product usage data into revenue insights for SaaS companies",
    ),
    Company(
        "Quantaflux Systems",
        "Enterprise SaaS",
        "1001-5000",
        "big",
        "whose supply-chain planning software serves global manufacturers",
    ),
    Company(
        "Ironleaf Bank Technology",
        "Banking",
        "10001+",
        "big",
        "the technology centre of a global retail and investment bank",
    ),
    Company(
        "Corvid Security",
        "Cybersecurity",
        "51-200",
        "startup",
        "building identity and access tooling for modern engineering teams",
    ),
    Company(
        "Meadowlark Quick Commerce",
        "Quick Commerce",
        "1001-5000",
        "product",
        "that delivers groceries in under 15 minutes in 25 cities",
    ),
    Company(
        "Driftwood Studio",
        "Collaboration SaaS",
        "201-500",
        "product",
        "building a whiteboard and design collaboration tool",
    ),
    Company(
        "Pebblepath Careers",
        "HR Tech",
        "11-50",
        "startup",
        "building an AI career agent that helps people find jobs through conversation",
    ),
    Company(
        "Arclight Semiconductors",
        "Semiconductors",
        "5001-10000",
        "big",
        "designing chips for data-centre AI accelerators",
    ),
]


# --------------------------------------------------------------------------- locations


@dataclass(frozen=True)
class Location:
    city: str
    country: str
    currency: str
    weight: int


LOCATIONS: list[Location] = [
    Location("Bengaluru", "India", "INR", 24),
    Location("Hyderabad", "India", "INR", 12),
    Location("Pune", "India", "INR", 8),
    Location("Gurugram", "India", "INR", 7),
    Location("Chennai", "India", "INR", 6),
    Location("Mumbai", "India", "INR", 5),
    Location("Noida", "India", "INR", 4),
    Location("San Francisco", "United States", "USD", 3),
    Location("New York", "United States", "USD", 3),
    Location("Seattle", "United States", "USD", 2),
    Location("Austin", "United States", "USD", 2),
    Location("London", "United Kingdom", "GBP", 5),
    Location("Berlin", "Germany", "EUR", 4),
    Location("Amsterdam", "Netherlands", "EUR", 2),
    Location("Singapore", "Singapore", "SGD", 3),
]

WORK_MODE_WEIGHTS: dict[str, int] = {"onsite": 40, "hybrid": 40, "remote": 20}


# --------------------------------------------------------------------------- levels and pay

LEVEL_WEIGHTS: dict[str, int] = {"internship": 12, "entry": 25, "mid": 30, "senior": 23, "lead": 10}

# (min_years options, max_years options); None means open-ended ("8+ years").
EXPERIENCE_YEARS: dict[str, tuple[list[int], list[int | None]]] = {
    "internship": ([0], [0, 1]),
    "entry": ([0, 1], [2, 3]),
    "mid": ([2, 3], [5, 6]),
    "senior": ([5, 6], [9, 10]),
    "lead": ([8, 10], [None, 15]),
}

# Base pay bands for a mid-tier product company. Interns: per month; everyone else: per year.
PAY_BANDS: dict[str, dict[str, tuple[int, int]]] = {
    "INR": {
        "internship": (25_000, 80_000),
        "entry": (800_000, 2_200_000),
        "mid": (1_800_000, 4_000_000),
        "senior": (3_500_000, 7_000_000),
        "lead": (6_000_000, 11_000_000),
    },
    "USD": {
        "internship": (6_000, 9_500),
        "entry": (95_000, 135_000),
        "mid": (125_000, 170_000),
        "senior": (160_000, 220_000),
        "lead": (200_000, 270_000),
    },
    "GBP": {
        "internship": (2_200, 3_200),
        "entry": (45_000, 62_000),
        "mid": (60_000, 85_000),
        "senior": (80_000, 110_000),
        "lead": (105_000, 140_000),
    },
    "EUR": {
        "internship": (1_800, 2_800),
        "entry": (50_000, 65_000),
        "mid": (62_000, 82_000),
        "senior": (78_000, 100_000),
        "lead": (95_000, 125_000),
    },
    "SGD": {
        "internship": (2_500, 4_000),
        "entry": (60_000, 85_000),
        "mid": (85_000, 120_000),
        "senior": (115_000, 160_000),
        "lead": (150_000, 210_000),
    },
}

# Rounding step per currency and period, so amounts look like real postings.
ROUNDING: dict[str, dict[str, int]] = {
    "INR": {"month": 5_000, "year": 50_000},
    "USD": {"month": 500, "year": 5_000},
    "GBP": {"month": 100, "year": 1_000},
    "EUR": {"month": 100, "year": 1_000},
    "SGD": {"month": 100, "year": 1_000},
}

SALARY_HIDDEN_PROBABILITY = 0.15


# --------------------------------------------------------------------------- role families


@dataclass(frozen=True)
class Track:
    """A concrete flavour of a role, e.g. 'backend with a Python stack'."""

    titles: list[str]
    intern_titles: list[str]
    core_skills: list[str]


@dataclass(frozen=True)
class RoleFamily:
    key: str
    weight: int
    pay_multiplier: float
    tracks: list[Track]
    optional_skills: list[str]
    teams: list[str]
    responsibilities: list[str]


ROLE_FAMILIES: list[RoleFamily] = [
    RoleFamily(
        key="backend",
        weight=18,
        pay_multiplier=1.0,
        tracks=[
            Track(
                ["Backend Engineer", "Software Engineer - Backend", "Backend Developer"],
                ["Backend Engineering Intern", "Software Engineer Intern (Backend)"],
                ["Python", "FastAPI", "PostgreSQL"],
            ),
            Track(
                ["Backend Engineer", "Software Engineer - Backend", "Python Developer"],
                ["Backend Engineering Intern"],
                ["Python", "Django", "PostgreSQL"],
            ),
            Track(
                ["Backend Engineer", "Java Developer", "Software Engineer - Backend"],
                ["Software Engineer Intern (Backend)"],
                ["Java", "Spring Boot", "MySQL"],
            ),
            Track(
                ["Backend Engineer", "Go Developer", "Software Engineer - Platform"],
                ["Backend Engineering Intern"],
                ["Go", "gRPC", "PostgreSQL"],
            ),
            Track(
                ["Backend Engineer", "Node.js Developer"],
                ["Backend Engineering Intern"],
                ["Node.js", "TypeScript", "MongoDB"],
            ),
        ],
        optional_skills=[
            "Redis",
            "Kafka",
            "Docker",
            "Kubernetes",
            "AWS",
            "GCP",
            "Microservices",
            "REST APIs",
            "System Design",
            "CI/CD",
            "RabbitMQ",
            "Elasticsearch",
        ],
        teams=["Payments", "Core Services", "Platform", "Search", "Checkout", "Identity"],
        responsibilities=[
            "Design, build and operate high-throughput APIs that serve millions of requests a day.",
            "Own services end to end: design docs, implementation, tests, deployment and on-call.",
            "Model data and write efficient queries; profile and fix slow endpoints.",
            "Break a monolith into well-defined services with clear contracts.",
            "Improve reliability with better monitoring, alerting and graceful degradation.",
            "Review code and help raise the engineering bar of the team.",
            "Work with product and design to turn requirements into technical plans.",
        ],
    ),
    RoleFamily(
        key="frontend",
        weight=9,
        pay_multiplier=0.95,
        tracks=[
            Track(
                ["Frontend Engineer", "UI Engineer", "Frontend Developer"],
                ["Frontend Engineering Intern"],
                ["JavaScript", "TypeScript", "React"],
            ),
            Track(
                ["Frontend Engineer", "Frontend Developer"],
                ["Frontend Engineering Intern"],
                ["TypeScript", "Vue.js", "CSS"],
            ),
        ],
        optional_skills=[
            "Next.js",
            "Redux",
            "HTML",
            "GraphQL",
            "Jest",
            "Webpack",
            "Tailwind CSS",
            "Accessibility",
            "Performance Optimization",
        ],
        teams=["Web Platform", "Growth", "Design Systems", "Merchant Dashboard", "Consumer App"],
        responsibilities=[
            "Build fast, accessible user interfaces used by millions of people.",
            "Own a shared component library and keep it consistent with the design system.",
            "Improve Core Web Vitals and bundle size across the product.",
            "Write unit and end-to-end tests for critical user journeys.",
            "Collaborate closely with designers to prototype and refine new features.",
            "Integrate with backend APIs and help shape their contracts.",
        ],
    ),
    RoleFamily(
        key="fullstack",
        weight=10,
        pay_multiplier=1.0,
        tracks=[
            Track(
                ["Full Stack Engineer", "Full Stack Developer", "Software Engineer - Full Stack"],
                ["Full Stack Developer Intern"],
                ["TypeScript", "React", "Node.js"],
            ),
            Track(
                ["Full Stack Engineer", "Software Engineer"],
                ["Software Engineering Intern"],
                ["Python", "Django", "React"],
            ),
        ],
        optional_skills=[
            "PostgreSQL",
            "MongoDB",
            "Next.js",
            "Express",
            "AWS",
            "Docker",
            "GraphQL",
            "REST APIs",
            "Redis",
        ],
        teams=["Product Engineering", "Growth", "Internal Tools", "Onboarding"],
        responsibilities=[
            "Ship features across the stack, from database schema to UI.",
            "Own small product areas end to end, including metrics and experiments.",
            "Build internal tools that save operations teams hours every week.",
            "Keep the codebase healthy with tests, refactoring and documentation.",
            "Pair with designers and product managers to iterate quickly with users.",
            "Debug production issues across frontend, backend and infrastructure.",
        ],
    ),
    RoleFamily(
        key="ml",
        weight=9,
        pay_multiplier=1.12,
        tracks=[
            Track(
                ["Machine Learning Engineer", "ML Engineer", "Applied Scientist"],
                ["Machine Learning Intern", "ML Research Intern"],
                ["Python", "PyTorch", "Machine Learning"],
            ),
            Track(
                ["Machine Learning Engineer", "Recommendation Systems Engineer"],
                ["Machine Learning Intern"],
                ["Python", "TensorFlow", "Recommender Systems"],
            ),
        ],
        optional_skills=[
            "scikit-learn",
            "MLflow",
            "Kubernetes",
            "SQL",
            "Spark",
            "Feature Engineering",
            "Model Deployment",
            "Computer Vision",
            "Airflow",
        ],
        teams=["Ranking", "Recommendations", "Fraud Detection", "Forecasting", "Personalisation"],
        responsibilities=[
            "Train, evaluate and ship models that directly move business metrics.",
            "Build feature pipelines and keep training and serving features consistent.",
            "Run offline evaluations and online A/B tests, and explain the results.",
            "Deploy models behind low-latency services and monitor them for drift.",
            "Work with data engineers to improve data quality and labelling.",
            "Read recent papers and turn promising ideas into experiments.",
        ],
    ),
    RoleFamily(
        key="ai",
        weight=10,
        pay_multiplier=1.15,
        tracks=[
            Track(
                ["AI Engineer", "LLM Engineer", "Applied AI Engineer", "Generative AI Engineer"],
                ["AI Engineering Intern", "Generative AI Intern"],
                ["Python", "LLMs", "RAG"],
            ),
            Track(
                ["AI Engineer", "Applied AI Engineer"],
                ["AI Engineering Intern"],
                ["Python", "LLMs", "Agents"],
            ),
        ],
        optional_skills=[
            "LangChain",
            "LlamaIndex",
            "Vector Databases",
            "Prompt Engineering",
            "FastAPI",
            "PyTorch",
            "LLM Evaluation",
            "Embeddings",
            "Hugging Face",
            "Fine-tuning",
            "AWS",
        ],
        teams=["AI Platform", "Assistant", "Search & Retrieval", "Agents", "Applied Research"],
        responsibilities=[
            "Build LLM-powered features such as assistants, agents and semantic search.",
            "Design retrieval pipelines: chunking, embeddings, hybrid search and re-ranking.",
            "Create evaluation sets and automated evals to catch regressions before release.",
            "Reduce latency and cost per request with caching, batching and model routing.",
            "Add guardrails, structured outputs and monitoring to production LLM systems.",
            "Prototype quickly with product teams and harden what works.",
        ],
    ),
    RoleFamily(
        key="data_engineering",
        weight=9,
        pay_multiplier=1.02,
        tracks=[
            Track(
                ["Data Engineer", "Big Data Engineer"],
                ["Data Engineering Intern"],
                ["Python", "SQL", "Spark"],
            ),
            Track(
                ["Analytics Engineer", "Data Engineer"],
                ["Data Engineering Intern"],
                ["SQL", "dbt", "Snowflake"],
            ),
        ],
        optional_skills=[
            "Airflow",
            "Kafka",
            "BigQuery",
            "AWS",
            "Databricks",
            "Data Modeling",
            "ETL",
            "Scala",
            "Python",
        ],
        teams=["Data Platform", "Analytics", "Data Infrastructure", "Finance Data"],
        responsibilities=[
            "Build reliable batch and streaming pipelines that feed analytics and ML.",
            "Model data in the warehouse so analysts can answer questions self-serve.",
            "Own data quality checks, SLAs and lineage for critical datasets.",
            "Optimise slow and expensive jobs on Spark and the warehouse.",
            "Partner with product teams to instrument events correctly.",
            "Automate deployments and testing of data pipelines.",
        ],
    ),
    RoleFamily(
        key="data_science",
        weight=8,
        pay_multiplier=1.0,
        tracks=[
            Track(
                ["Data Scientist", "Product Data Scientist"],
                ["Data Science Intern"],
                ["Python", "SQL", "Statistics"],
            ),
            Track(
                ["Data Analyst", "Product Analyst", "Business Analyst"],
                ["Data Analyst Intern"],
                ["SQL", "Excel", "Tableau"],
            ),
        ],
        optional_skills=[
            "Pandas",
            "Power BI",
            "A/B Testing",
            "Machine Learning",
            "Looker",
            "R",
            "Forecasting",
            "Python",
        ],
        teams=["Growth Analytics", "Product Insights", "Marketing Science", "Risk"],
        responsibilities=[
            "Design and analyse experiments and turn results into product decisions.",
            "Build dashboards and metrics that leadership uses every week.",
            "Dig into user behaviour to find the next big growth opportunity.",
            "Build forecasting and segmentation models for planning.",
            "Define metrics with product managers and keep them trustworthy.",
            "Present findings clearly to technical and non-technical audiences.",
        ],
    ),
    RoleFamily(
        key="devops",
        weight=8,
        pay_multiplier=1.0,
        tracks=[
            Track(
                ["DevOps Engineer", "Site Reliability Engineer", "Platform Engineer"],
                ["DevOps Intern"],
                ["Linux", "Kubernetes", "AWS"],
            ),
            Track(
                ["Cloud Engineer", "Site Reliability Engineer"],
                ["Cloud Engineering Intern"],
                ["Linux", "Terraform", "GCP"],
            ),
            Track(["DevOps Engineer", "Cloud Engineer"], ["DevOps Intern"], ["Azure", "Kubernetes", "CI/CD"]),
        ],
        optional_skills=[
            "Docker",
            "Prometheus",
            "Grafana",
            "Ansible",
            "Python",
            "Go",
            "Bash",
            "Helm",
            "Observability",
            "Terraform",
        ],
        teams=["Infrastructure", "Reliability", "Developer Productivity", "Cloud Platform"],
        responsibilities=[
            "Run and scale Kubernetes clusters that host hundreds of services.",
            "Manage infrastructure as code and make environments reproducible.",
            "Define SLOs, improve alerting and lead incident reviews.",
            "Speed up CI/CD pipelines and make deployments safe and boring.",
            "Reduce cloud costs without hurting reliability.",
            "Harden systems against failures with chaos testing and capacity planning.",
        ],
    ),
    RoleFamily(
        key="mobile",
        weight=7,
        pay_multiplier=0.97,
        tracks=[
            Track(
                ["Android Engineer", "Android Developer"],
                ["Android Development Intern"],
                ["Kotlin", "Android", "Jetpack Compose"],
            ),
            Track(["iOS Engineer", "iOS Developer"], ["iOS Development Intern"], ["Swift", "iOS", "SwiftUI"]),
            Track(
                ["Mobile Engineer", "Flutter Developer"],
                ["Mobile Development Intern"],
                ["Flutter", "Dart", "Firebase"],
            ),
            Track(
                ["Mobile Engineer", "React Native Developer"],
                ["Mobile Development Intern"],
                ["React Native", "TypeScript", "JavaScript"],
            ),
        ],
        optional_skills=[
            "REST APIs",
            "GraphQL",
            "CI/CD",
            "Unit Testing",
            "App Performance",
            "Offline Storage",
        ],
        teams=["Consumer App", "Driver App", "Merchant App", "Mobile Platform"],
        responsibilities=[
            "Build smooth, reliable mobile experiences used daily by millions.",
            "Improve app start-up time, crash rate and battery usage.",
            "Ship features behind flags and measure their impact.",
            "Maintain shared mobile libraries and release tooling.",
            "Work with backend engineers to design efficient APIs for mobile.",
            "Support older devices and poor network conditions gracefully.",
        ],
    ),
    RoleFamily(
        key="qa",
        weight=5,
        pay_multiplier=0.85,
        tracks=[
            Track(
                ["QA Engineer", "SDET", "Test Automation Engineer"],
                ["QA Intern"],
                ["Test Automation", "Selenium", "Java"],
            ),
            Track(
                ["SDET", "QA Automation Engineer"],
                ["QA Intern"],
                ["Test Automation", "Playwright", "TypeScript"],
            ),
            Track(
                ["QA Engineer", "Test Automation Engineer"],
                ["QA Intern"],
                ["Test Automation", "Cypress", "Python"],
            ),
        ],
        optional_skills=[
            "API Testing",
            "Postman",
            "Jenkins",
            "CI/CD",
            "Performance Testing",
            "JMeter",
            "SQL",
        ],
        teams=["Quality Engineering", "Release Engineering", "Payments QA"],
        responsibilities=[
            "Build and maintain automated test suites for web, mobile and APIs.",
            "Define test strategy for new features with developers and product.",
            "Run performance and load tests before major launches.",
            "Make test results visible and flaky tests rare.",
            "Investigate production issues and add regression tests.",
        ],
    ),
    RoleFamily(
        key="product",
        weight=4,
        pay_multiplier=1.05,
        tracks=[
            Track(
                ["Product Manager", "Technical Product Manager"],
                ["Product Management Intern"],
                ["Product Management", "Roadmapping", "Analytics"],
            ),
        ],
        optional_skills=["SQL", "A/B Testing", "User Research", "Agile", "Jira", "Stakeholder Management"],
        teams=["Payments", "Growth", "Platform", "AI Products"],
        responsibilities=[
            "Own the roadmap for a product area and tie it to clear metrics.",
            "Talk to users every week and turn insights into specs.",
            "Prioritise ruthlessly with engineering and design partners.",
            "Run experiments and decide based on data.",
            "Communicate plans and progress to leadership and other teams.",
        ],
    ),
    RoleFamily(
        key="security",
        weight=3,
        pay_multiplier=1.05,
        tracks=[
            Track(
                ["Security Engineer", "Application Security Engineer"],
                ["Security Engineering Intern"],
                ["Application Security", "Python", "OWASP"],
            ),
            Track(
                ["Cloud Security Engineer", "Security Engineer"],
                ["Security Engineering Intern"],
                ["Cloud Security", "AWS", "Threat Modeling"],
            ),
        ],
        optional_skills=[
            "Penetration Testing",
            "SIEM",
            "Incident Response",
            "Kubernetes",
            "Go",
            "Identity and Access Management",
        ],
        teams=["Product Security", "Security Operations", "Cloud Security"],
        responsibilities=[
            "Review designs and code for security issues and help teams fix them.",
            "Run threat-modelling sessions for new features.",
            "Build tooling that finds vulnerabilities automatically in CI.",
            "Respond to security incidents and write clear post-mortems.",
            "Harden cloud accounts, secrets management and access controls.",
        ],
    ),
]

LEVEL_TITLE_PATTERNS: dict[str, list[str]] = {
    "entry": ["Associate {t}", "Junior {t}", "{t} I"],
    "mid": ["{t}", "{t} II"],
    "senior": ["Senior {t}"],
    "lead": ["Staff {t}", "Lead {t}", "Principal {t}"],
}

GENERIC_REQUIREMENTS: list[str] = [
    "Clear written and verbal communication.",
    "Comfort working in a fast-moving and sometimes ambiguous environment.",
    "A habit of writing tests and reviewing code carefully.",
    "An ownership mindset: you ship, measure and iterate.",
    "Curiosity and a willingness to learn new tools quickly.",
]

PERKS_BY_COUNTRY: dict[str, list[str]] = {
    "India": [
        "Health insurance for you and your family",
        "Annual learning budget",
        "Employee stock options (ESOPs)",
        "Flexible working hours",
        "Home-office setup allowance",
        "Meal and commute allowances",
    ],
    "United States": [
        "Medical, dental and vision coverage",
        "401(k) matching",
        "Equity",
        "Generous parental leave",
        "Home-office stipend",
    ],
    "United Kingdom": [
        "Private medical insurance",
        "Pension contributions",
        "Equity",
        "25 days of paid holiday",
        "Learning budget",
    ],
    "Germany": [
        "Public transport ticket",
        "Company pension plan",
        "30 days of paid holiday",
        "Learning budget",
        "Relocation support",
    ],
    "Netherlands": [
        "Pension plan",
        "Relocation support and 30% ruling assistance",
        "Learning budget",
        "Commute allowance",
    ],
    "Singapore": [
        "Medical and dental coverage",
        "Annual performance bonus",
        "Learning budget",
        "Flexible working hours",
    ],
}

INTERN_PERKS: dict[str, str] = {
    "India": "Pre-placement offer (PPO) for strong performers",
    "default": "Return-offer opportunity for strong performers",
}


# --------------------------------------------------------------------------- generation


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _round_to(value: float, step: int) -> int:
    return int(round(value / step) * step)


# Letters whose spoken name starts with a vowel sound ("an HR team", "an ML engineer").
_VOWEL_SOUND_ACRONYM_LETTERS = set("AEFHILMNORSX")


def _with_article(phrase: str) -> str:
    """Prefix ``phrase`` with 'a' or 'an' based on how its first word is pronounced."""
    first_word = phrase.split()[0]
    if first_word.isupper() and len(first_word) > 1:
        vowel_sound = first_word[0] in _VOWEL_SOUND_ACRONYM_LETTERS
    else:
        vowel_sound = first_word[0].lower() in "aeiou"
    return f"{'an' if vowel_sound else 'a'} {phrase}"


def _industry_phrase(industry: str) -> str:
    """Lower-case an industry name for use mid-sentence, keeping acronyms such as IT or SaaS."""

    def keep_case(word: str) -> bool:
        return word.isupper() or word[1:] != word[1:].lower()

    return " ".join(word if keep_case(word) else word.lower() for word in industry.split())


def _pick_title(rng: random.Random, track: Track, level: str) -> str:
    if level == "internship":
        return rng.choice(track.intern_titles)
    base = rng.choice(track.titles)
    if level == "entry" and "Product Manager" in base:
        return "Associate Product Manager"
    return rng.choice(LEVEL_TITLE_PATTERNS[level]).format(t=base)


def _salary(
    rng: random.Random, currency: str, level: str, company: Company, family: RoleFamily
) -> tuple[str, str, str]:
    """Return (salary_min, salary_max, salary_period) as CSV strings; empty when hidden."""
    period = "month" if level == "internship" else "year"
    if rng.random() < SALARY_HIDDEN_PROBABILITY:
        return "", "", ""
    low, high = PAY_BANDS[currency][level]
    multiplier = TIER_MULTIPLIER[company.tier] * family.pay_multiplier
    span = high - low
    start = (low + rng.uniform(0.0, 0.45) * span) * multiplier
    end = start * rng.uniform(1.15, 1.45)
    step = ROUNDING[currency][period]
    salary_min = _round_to(start, step)
    salary_max = max(_round_to(end, step), salary_min + step)
    return str(salary_min), str(salary_max), period


def _skills(rng: random.Random, track: Track, family: RoleFamily) -> list[str]:
    optional = [s for s in family.optional_skills if s not in track.core_skills]
    chosen = list(track.core_skills) + rng.sample(optional, k=min(len(optional), rng.randint(2, 4)))
    return chosen


def _noisy_skills_field(rng: random.Random, skills: list[str]) -> str:
    """Join skills with '|' and inject the inconsistencies real exports contain."""
    noisy = list(skills)
    if rng.random() < 0.08:  # inconsistent casing
        index = rng.randrange(len(noisy))
        noisy[index] = noisy[index].lower()
    if rng.random() < 0.03:  # duplicate skill with different casing
        noisy.append(noisy[0].upper())
    separator = " | " if rng.random() < 0.10 else "|"
    return separator.join(noisy)


def _description(
    rng: random.Random,
    *,
    company: Company,
    family: RoleFamily,
    title: str,
    level: str,
    location: Location,
    work_mode: str,
    skills: list[str],
    min_years: int,
    max_years: int | None,
    employment_type: str,
) -> str:
    team = rng.choice(family.teams)
    place = location.country if work_mode == "remote" else f"{location.city}, {location.country}"
    mode_sentence = {
        "onsite": f"This role is based in our {location.city} office.",
        "hybrid": f"This is a hybrid role: you will spend about three days a week in our {location.city} office.",
        "remote": f"This role is fully remote; you can work from anywhere in {location.country}.",
    }[work_mode]
    if level == "internship":
        experience_line = (
            "Currently pursuing or recently completed a degree in computer science or a related field."
        )
    elif max_years is None:
        experience_line = f"{min_years}+ years of relevant professional experience."
    else:
        experience_line = f"{min_years}-{max_years} years of relevant professional experience."

    core, extra = skills[:3], skills[3:]
    responsibilities = rng.sample(family.responsibilities, k=min(4, len(family.responsibilities)))
    requirements = [
        experience_line,
        f"Strong hands-on experience with {', '.join(core[:-1])} and {core[-1]}.",
        *rng.sample(GENERIC_REQUIREMENTS, k=2),
    ]
    nice_to_have = [f"Experience with {skill}." for skill in extra] or ["Open-source contributions."]
    nice_to_have.append(f"Experience in the {_industry_phrase(company.industry)} domain.")

    perks = rng.sample(PERKS_BY_COUNTRY[location.country], k=3)
    if level == "internship":
        perks.insert(0, INTERN_PERKS.get(location.country, INTERN_PERKS["default"]))
    contract_note = ""
    if employment_type == "contract":
        contract_note = " This is a 12-month contract with the possibility of extension."
    elif employment_type == "part_time":
        contract_note = " This is a part-time role (about 20 hours a week)."

    def bullets(items: list[str]) -> str:
        return "\n".join(f"- {item}" for item in items)

    return (
        f"About {company.name}\n"
        f"{company.name} is {_with_article(_industry_phrase(company.industry))} company {company.blurb}.\n\n"
        f"The role\n"
        f"We are hiring {_with_article(title)} to join our {team} team ({place}). {mode_sentence}{contract_note}\n\n"
        f"What you'll do\n{bullets(responsibilities)}\n\n"
        f"What we're looking for\n{bullets(requirements)}\n\n"
        f"Nice to have\n{bullets(nice_to_have)}\n\n"
        f"Perks\n{bullets(perks)}"
    )


def _employment_type(rng: random.Random, level: str) -> str:
    if level == "internship":
        return "internship"
    return rng.choices(["full_time", "contract", "part_time"], weights=[90, 8, 2])[0]


def generate_rows(count: int, seed: int) -> list[dict[str, str]]:
    """Build ``count`` job postings deterministically from ``seed``."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for index in range(1, count + 1):
        company = rng.choice(COMPANIES)
        family = rng.choices(ROLE_FAMILIES, weights=[f.weight for f in ROLE_FAMILIES])[0]
        track = rng.choice(family.tracks)
        level = rng.choices(list(LEVEL_WEIGHTS), weights=list(LEVEL_WEIGHTS.values()))[0]
        location = rng.choices(LOCATIONS, weights=[loc.weight for loc in LOCATIONS])[0]
        work_mode = rng.choices(list(WORK_MODE_WEIGHTS), weights=list(WORK_MODE_WEIGHTS.values()))[0]
        employment_type = _employment_type(rng, level)

        min_options, max_options = EXPERIENCE_YEARS[level]
        min_years = rng.choice(min_options)
        max_years = rng.choice(max_options)

        title = _pick_title(rng, track, level)
        skills = _skills(rng, track, family)
        salary_min, salary_max, period = _salary(rng, location.currency, level, company, family)
        posted_at = ANCHOR_DATE - timedelta(
            days=rng.randint(0, MAX_POSTING_AGE_DAYS),
            hours=rng.randint(0, 23),
            minutes=rng.choice([0, 15, 30, 45]),
        )
        external_id = f"JP-{index:05d}"
        company_slug = _slug(company.name)

        # Light, realistic noise the seed script is expected to clean.
        noisy_title = f"{title} " if rng.random() < 0.05 else title
        noisy_company = company.name.lower() if rng.random() < 0.02 else company.name

        rows.append(
            {
                "external_id": external_id,
                "title": noisy_title,
                "company_name": noisy_company,
                "company_industry": company.industry,
                "company_size": company.size,
                "company_website": f"https://{company_slug}.example",
                "location_city": "" if work_mode == "remote" else location.city,
                "location_country": location.country,
                "work_mode": work_mode,
                "employment_type": employment_type,
                "experience_level": level,
                "min_experience_years": str(min_years),
                "max_experience_years": "" if max_years is None else str(max_years),
                "salary_min": salary_min,
                "salary_max": salary_max,
                "salary_currency": location.currency if salary_min else "",
                "salary_period": period,
                "skills": _noisy_skills_field(rng, skills),
                "description": _description(
                    rng,
                    company=company,
                    family=family,
                    title=title,
                    level=level,
                    location=location,
                    work_mode=work_mode,
                    skills=skills,
                    min_years=min_years,
                    max_years=max_years,
                    employment_type=employment_type,
                ),
                "posted_at": posted_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "apply_url": f"https://careers.{company_slug}.example/jobs/{external_id.lower()}",
            }
        )
    return rows


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rows", type=int, default=400, help="number of postings to generate")
    parser.add_argument("--seed", type=int, default=42, help="random seed (same seed -> same file)")
    parser.add_argument("--out", type=Path, default=Path("data/jobs.csv"), help="output CSV path")
    args = parser.parse_args()

    rows = generate_rows(args.rows, args.seed)
    write_csv(rows, args.out)
    print(f"Wrote {len(rows)} postings to {args.out}")


if __name__ == "__main__":
    main()
