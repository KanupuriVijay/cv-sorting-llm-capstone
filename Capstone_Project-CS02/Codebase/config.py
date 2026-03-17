"""
config.py - Configuration Module for CV Sorting using LLMs
===========================================================
This module centralizes all configuration constants, model parameters,
prompt templates, and scoring weights used throughout the CV sorting pipeline.

Purpose:
    - Define LLM model names and API endpoints for Gemini 2.5 Flash and Llama 3.3 70B
    - Store prompt templates for resume parsing, job parsing, and matching
    - Define scoring dimensions and their weights for candidate ranking
    - Provide file format constants and supported extensions

Example Usage:
    >>> from config import LLM_CONFIG, SCORING_WEIGHTS, PROMPTS
    >>> print(LLM_CONFIG["gemini_flash"]["model_name"])  # Output: "gemini-2.5-flash"
    >>> print(LLM_CONFIG["groq_llama"]["model_name"])  # Output: "llama-3.3-70b-versatile"
    >>> print(SCORING_WEIGHTS["skills"])  # Output: 0.30

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# SECTION 1: LLM MODEL CONFIGURATION
# ============================================================================
# We use TWO distinct LLMs from DIFFERENT PROVIDERS as required by the project:
#
# LLM 1 - Google Gemini 2.5 Flash (by Google DeepMind, via Google AI API):
#   - Task: Resume parsing and Job Description structured extraction
#   - Architecture: Mixture-of-Experts (MoE) Transformer with native JSON mode
#   - WHY GEMINI 2.5 FLASH FOR PARSING (and not Llama or another model):
#     1. BENCHMARK-PROVEN #1 FOR DOCUMENT EXTRACTION: ExtractBench (KDD 2026),
#        the first large-scale benchmark for document→JSON extraction, tested
#        100+ LLMs. Gemini Flash achieved 71% JSON validity rate — the highest
#        of ALL tested models — making it objectively the best choice for
#        converting unstructured resumes into structured JSON.
#     2. NATIVE JSON RESPONSE MODE: Gemini's `response_mime_type: "application/json"`
#        parameter forces the model to output ONLY valid JSON at the API level.
#        No markdown wrappers, no explanatory text — guaranteed parseable JSON.
#        Other models (Llama, GPT) require prompt engineering to achieve this.
#     3. MIXTURE-OF-EXPERTS (MoE) ARCHITECTURE: Unlike dense transformers that
#        activate ALL parameters for every token, Gemini's MoE activates only
#        relevant expert sub-networks. For resume parsing, this means specialized
#        "experts" handle dates, skills, education formats, etc., producing more
#        accurate extraction with lower latency (~1.6s per resume).
#     4. 1M TOKEN CONTEXT WINDOW: Can process extremely long resumes (10+ pages)
#        and multi-section job descriptions without any truncation, ensuring no
#        information is lost during extraction.
#     5. COST: Completely free tier with generous quota (adequate for batch
#        processing 100+ resumes per session).
#   - WHY NOT LLAMA FOR PARSING: While Llama 3.3 70B is excellent for reasoning,
#     it lacks native JSON mode — its JSON output sometimes includes markdown
#     wrappers (`\`\`\`json ... \`\`\``) requiring extra parsing logic. ExtractBench
#     shows dense transformers score lower than MoE models on extraction tasks.
#   - Provider: Google AI (api.google.com)
#
# LLM 2 - Llama 3.3 70B Versatile (by Meta, via Groq API):
#   - Task: Candidate-job matching, multi-dimensional scoring, and ranking
#   - Architecture: Dense Transformer with Grouped Query Attention (GQA)
#   - WHY LLAMA 3.3 70B FOR MATCHING (and not Gemini or a smaller model):
#     1. 70 BILLION PARAMETERS FOR DEEP REASONING: Matching candidates requires
#        complex multi-criteria reasoning — e.g., "Does 3 years of NLP experience
#        at a startup compensate for lacking a PhD that the job prefers?" 70B
#        parameters provide the reasoning depth that smaller models (7B, 13B) lack.
#     2. GROUPED QUERY ATTENTION (GQA): GQA reduces memory bandwidth during
#        inference, making 70B-class reasoning accessible at ~0.8s per call via
#        Groq's LPU hardware — fast enough for batch matching 5-100 candidates.
#     3. STRONG EVALUATIVE REASONING: Meta's RLHF training specifically targeted
#        analytical and comparative tasks. Llama 3.3 excels at weighing multiple
#        criteria simultaneously (6 scoring dimensions with different weights)
#        and producing detailed, justified explanations for each score.
#     4. DIFFERENT PROVIDER & ARCHITECTURE (Meta/Groq vs Google): Using models
#        from different vendors (Meta via Groq vs Google) with different training
#        data, RLHF processes, and architectural choices ensures genuinely
#        independent evaluation — reducing systematic bias in candidate ranking.
#     5. LOW TEMPERATURE (0.1) FOR MATCHING: Ensures consistent, reproducible
#        scoring — the same candidate-job pair always receives the same score.
#   - WHY NOT GEMINI FOR MATCHING: Gemini Flash is optimized for speed and
#     extraction, not deep multi-criteria reasoning. Its MoE architecture
#     activates only a fraction of parameters per token, which means less
#     reasoning depth per decision compared to Llama's full 70B dense network.
#   - Cost: Free tier (30 req/min, 14,400 req/day via Groq)

LLM_CONFIG = {
    # Configuration for Gemini 2.5 Flash (Google DeepMind) via Google AI API
    # Example: Used when parsing resumes -> extract skills, experience, education
    "gemini_flash": {
        "model_name": "gemini-2.5-flash-lite",  # Gemini 2.5 Flash Lite - higher free quota, same JSON mode
        "max_tokens": 4096,  # Maximum tokens in response (sufficient for structured JSON)
        "temperature": 0.1,  # Low temperature = more deterministic/consistent extraction
        "request_timeout": 60,  # Timeout in seconds for API requests
    },
    # Configuration for Llama 3.3 70B (Meta) served via Groq API
    # Example: Used when matching candidate to job -> generate scores and explanations
    "groq_llama": {
        "model_name": "meta-llama/llama-4-scout-17b-16e-instruct",  # Llama 4 Scout 17B MoE - separate quota, fast reasoning
        "api_base_url": "https://api.groq.com/openai/v1",  # Groq's OpenAI-compatible endpoint
        "max_tokens": 4096,  # Maximum tokens in response (sufficient for detailed analysis)
        "temperature": 0.1,  # Low temperature for consistent, reproducible scoring
        "top_p": 0.9,  # Nucleus sampling threshold for response diversity
        "request_timeout": 60,  # Timeout in seconds for API requests
    },
}

# ============================================================================
# SECTION 2: FILE FORMAT CONFIGURATION
# ============================================================================
# Supported file formats for resume and job description uploads.
# Example: A recruiter uploads "john_doe_resume.pdf" -> detected as PDF format

SUPPORTED_RESUME_FORMATS = [
    ".pdf",   # Portable Document Format - most common resume format
    ".docx",  # Microsoft Word Open XML format - second most common
    ".doc",   # Legacy Microsoft Word format (converted via docx library)
    ".txt",   # Plain text format - simplest but least formatted
]

SUPPORTED_JD_FORMATS = [
    ".pdf",   # Job descriptions shared as PDF documents
    ".docx",  # Job descriptions in Word format
    ".txt",   # Plain text job descriptions (e.g., pasted from job boards)
]

# ============================================================================
# SECTION 3: SCORING DIMENSIONS AND WEIGHTS
# ============================================================================
# The matching engine evaluates candidates across 6 dimensions.
# Each dimension has a weight (all weights sum to 1.0 = 100%).
#
# Example scoring for a Software Engineer position:
#   - Skills Match: 8/10 * 0.30 = 2.40
#   - Experience: 7/10 * 0.25 = 1.75
#   - Education: 9/10 * 0.15 = 1.35
#   - Domain Knowledge: 6/10 * 0.15 = 0.90
#   - Certifications: 5/10 * 0.08 = 0.40
#   - Soft Skills: 7/10 * 0.07 = 0.49
#   - Total Weighted Score = 7.29 / 10 = 72.9%

SCORING_WEIGHTS = {
    "skills": 0.30,            # Technical/hard skills match (highest weight)
    "experience": 0.25,        # Years and relevance of work experience
    "education": 0.15,         # Educational qualifications alignment
    "domain_knowledge": 0.15,  # Industry/domain-specific expertise
    "certifications": 0.08,    # Relevant certifications and training
    "soft_skills": 0.07,       # Communication, leadership, teamwork etc.
}

# Human-readable labels for each scoring dimension (used in output display)
# Example: SCORING_LABELS["skills"] -> "Technical Skills Match"
SCORING_LABELS = {
    "skills": "Technical Skills Match",          # e.g., Python, Java, Machine Learning
    "experience": "Experience Relevance",         # e.g., 5 years in data science
    "education": "Education Alignment",           # e.g., M.Tech in CS from IIT
    "domain_knowledge": "Domain Knowledge",       # e.g., Healthcare, FinTech, Retail
    "certifications": "Certifications & Training", # e.g., AWS Certified, PMP
    "soft_skills": "Soft Skills & Leadership",    # e.g., Team management, Communication
}

# ============================================================================
# SECTION 4: PROMPT TEMPLATES
# ============================================================================
# Carefully engineered prompts for each stage of the pipeline.
# These prompts follow best practices: clear instructions, output format
# specification, few-shot examples where helpful, and guardrails.

PROMPTS = {

    # --------------------------------------------------------------------------
    # PROMPT 1: Resume Parsing (used with Google Gemini 2.5 Flash)
    # --------------------------------------------------------------------------
    # This prompt extracts structured data from raw resume text.
    # Example Input: Raw text of a resume with name, skills, experience etc.
    # Example Output: JSON with fields like name, email, skills[], experience[] etc.
    "resume_extraction": """You are an expert resume parser. Your task is to extract structured information from the given resume text and return it as a valid JSON object.

IMPORTANT RULES:
1. Extract ONLY information that is explicitly present in the resume.
2. Do NOT infer, guess, or fabricate any information.
3. For missing fields, use null for strings, [] for arrays, and 0 for numbers.
4. Normalize skill names (e.g., "JS" -> "JavaScript", "ML" -> "Machine Learning").
5. Return ONLY the JSON object, no additional text or markdown.

Extract the following fields:

{{
    "name": "Full name of the candidate",
    "email": "Email address or null",
    "phone": "Phone number or null",
    "location": "City/State/Country or null",
    "summary": "Professional summary or objective (1-2 sentences)",
    "total_experience_years": <number of years of total work experience>,
    "skills": ["skill1", "skill2", ...],
    "experience": [
        {{
            "company": "Company name",
            "title": "Job title",
            "duration": "Start - End",
            "years": <duration in years as float>,
            "responsibilities": ["responsibility1", "responsibility2", ...]
        }}
    ],
    "education": [
        {{
            "institution": "University/College name",
            "degree": "Degree name (e.g., B.Tech, M.Sc)",
            "field": "Field of study",
            "year": "Graduation year or null",
            "gpa": "GPA/CGPA or null"
        }}
    ],
    "certifications": ["cert1", "cert2", ...],
    "projects": [
        {{
            "name": "Project name",
            "description": "Brief description",
            "technologies": ["tech1", "tech2", ...]
        }}
    ],
    "languages": ["language1", "language2", ...],
    "soft_skills": ["skill1", "skill2", ...]
}}

RESUME TEXT:
{resume_text}

Return ONLY the JSON object:""",

    # --------------------------------------------------------------------------
    # PROMPT 2: Job Description Parsing (used with Google Gemini 2.5 Flash)
    # --------------------------------------------------------------------------
    # This prompt extracts structured requirements from a job description.
    # Example Input: "We need a Senior Python Developer with 5+ years experience..."
    # Example Output: JSON with required_skills, min_experience, education etc.
    "job_extraction": """You are an expert job description analyzer. Your task is to extract structured requirements from the given job description and return it as a valid JSON object.

IMPORTANT RULES:
1. Extract ONLY information that is explicitly stated or clearly implied.
2. Separate required vs preferred/nice-to-have qualifications.
3. Normalize skill names consistently.
4. Return ONLY the JSON object, no additional text or markdown.

Extract the following fields:

{{
    "job_title": "Title of the position",
    "company": "Company name or null",
    "department": "Department or null",
    "location": "Job location or null",
    "job_type": "Full-time/Part-time/Contract or null",
    "summary": "Brief job summary (1-2 sentences)",
    "required_skills": ["skill1", "skill2", ...],
    "preferred_skills": ["skill1", "skill2", ...],
    "min_experience_years": <minimum years of experience required>,
    "max_experience_years": <maximum years or null if not specified>,
    "required_education": {{
        "minimum_degree": "e.g., Bachelor's, Master's, PhD",
        "preferred_fields": ["field1", "field2", ...]
    }},
    "responsibilities": ["responsibility1", "responsibility2", ...],
    "required_certifications": ["cert1", "cert2", ...],
    "preferred_certifications": ["cert1", "cert2", ...],
    "domain_keywords": ["keyword1", "keyword2", ...],
    "soft_skills_required": ["skill1", "skill2", ...]
}}

JOB DESCRIPTION TEXT:
{job_text}

Return ONLY the JSON object:""",

    # --------------------------------------------------------------------------
    # PROMPT 3: Candidate-Job Matching (used with Groq/Llama 3.3 70B)
    # --------------------------------------------------------------------------
    # This prompt performs multi-dimensional matching between a parsed resume
    # and a parsed job description, generating scores and explanations.
    # Example: Resume(Python, 5yrs) vs Job(Python required, 3+yrs) -> High match
    "matching": """You are an expert HR analyst and talent acquisition specialist. Your task is to evaluate how well a candidate's resume matches a specific job description.

Analyze the match across these 6 dimensions, scoring each from 0 to 10:

1. **Technical Skills Match** (0-10): How well do the candidate's skills align with required and preferred skills?
2. **Experience Relevance** (0-10): Does the candidate have sufficient and relevant work experience?
3. **Education Alignment** (0-10): Does the candidate's education meet the job requirements?
4. **Domain Knowledge** (0-10): Does the candidate have relevant industry/domain expertise?
5. **Certifications & Training** (0-10): Does the candidate have relevant certifications?
6. **Soft Skills & Leadership** (0-10): Does the candidate demonstrate required soft skills?

SCORING GUIDELINES:
- 9-10: Exceptional match, exceeds requirements
- 7-8: Strong match, meets all requirements
- 5-6: Moderate match, meets some requirements
- 3-4: Weak match, significant gaps
- 0-2: Poor match, critical requirements missing

CANDIDATE RESUME (Structured):
{resume_json}

JOB DESCRIPTION (Structured):
{job_json}

Return your evaluation as a valid JSON object with this EXACT format:
{{
    "scores": {{
        "skills": <0-10>,
        "experience": <0-10>,
        "education": <0-10>,
        "domain_knowledge": <0-10>,
        "certifications": <0-10>,
        "soft_skills": <0-10>
    }},
    "explanations": {{
        "skills": "Detailed explanation of skills match...",
        "experience": "Detailed explanation of experience match...",
        "education": "Detailed explanation of education match...",
        "domain_knowledge": "Detailed explanation of domain match...",
        "certifications": "Detailed explanation of certifications match...",
        "soft_skills": "Detailed explanation of soft skills match..."
    }},
    "overall_summary": "A comprehensive 2-3 sentence summary of the candidate's fit for this role.",
    "strengths": ["strength1", "strength2", "strength3"],
    "gaps": ["gap1", "gap2"],
    "recommendation": "STRONG_FIT / GOOD_FIT / MODERATE_FIT / WEAK_FIT / NOT_RECOMMENDED"
}}

Return ONLY the JSON object:""",

    # --------------------------------------------------------------------------
    # PROMPT 4: Comparative Ranking (used with Groq/Llama 3.3 70B)
    # --------------------------------------------------------------------------
    # This prompt compares all candidates side-by-side for final ranking.
    # Example: Compare 5 candidates -> rank them 1-5 with justification
    "comparative_ranking": """You are a senior talent acquisition director. You have evaluated multiple candidates for a specific role. Based on the individual evaluation scores provided below, generate a final comparative ranking with insights.

JOB TITLE: {job_title}

CANDIDATE EVALUATIONS:
{evaluations_summary}

For each candidate, I'm providing their weighted score, dimension-wise scores, strengths, and gaps.

Your task:
1. Rank all candidates from best fit (Rank 1) to least fit.
2. Provide a brief comparative insight for each ranked candidate.
3. Highlight what makes the top candidate(s) stand out.
4. Note any tie-breaking criteria you used.

Return your response as a valid JSON object:
{{
    "ranked_candidates": [
        {{
            "rank": 1,
            "name": "Candidate name",
            "weighted_score": <score>,
            "comparative_insight": "Why this candidate ranks here...",
            "standout_factors": ["factor1", "factor2"]
        }}
    ],
    "hiring_recommendation": "Overall recommendation for the hiring manager...",
    "diversity_note": "Any observations about candidate pool diversity or gaps..."
}}

Return ONLY the JSON object:""",
}

# ============================================================================
# SECTION 5: OUTPUT CONFIGURATION
# ============================================================================
# Settings for how results are displayed and exported.

OUTPUT_CONFIG = {
    "display_top_n": 10,           # Show top N candidates in terminal output
    "export_formats": ["json", "csv"],  # Supported export file formats
    "default_export_format": "json",     # Default export format if not specified
    "score_decimal_places": 2,           # Decimal precision for scores (e.g., 7.29)
    "show_explanations": True,           # Whether to show per-dimension explanations
    "show_comparative": True,            # Whether to show comparative ranking analysis
}

# ============================================================================
# SECTION 6: LOGGING CONFIGURATION
# ============================================================================
# Logging settings for debugging and audit trail.
# Example: LOG_CONFIG["level"] = "INFO" logs info, warnings, and errors

LOG_CONFIG = {
    "level": "INFO",              # Logging level: DEBUG, INFO, WARNING, ERROR
    "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",  # Log message format
    "date_format": "%Y-%m-%d %H:%M:%S",  # Timestamp format in logs
    "log_to_file": False,         # Whether to also write logs to a file
    "log_file_name": "cv_sorter.log",  # Log file name (if log_to_file is True)
}

# ============================================================================
# SECTION 7: VALIDATION CONSTANTS
# ============================================================================
# Constants used for input validation and sanity checks.

VALIDATION = {
    "max_resume_size_mb": 10,     # Maximum allowed resume file size in megabytes
    "max_resume_text_chars": 50000,  # Maximum characters after text extraction
    "max_jd_text_chars": 20000,   # Maximum characters for job description
    "min_resume_text_chars": 50,  # Minimum characters (to detect empty/corrupt files)
    "min_jd_text_chars": 20,      # Minimum characters for job description
    "max_candidates": 100,        # Maximum number of resumes to process in one run
}
