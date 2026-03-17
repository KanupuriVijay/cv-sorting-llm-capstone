"""
similarity_scorer.py - TF-IDF & Embedding-Based Similarity Scorer
==================================================================
This module implements a baseline NLP similarity scoring system using
TF-IDF (Term Frequency-Inverse Document Frequency) vectorization and
cosine similarity to compare candidate resumes against job descriptions.

PURPOSE: Provides a non-LLM, algorithmic baseline to complement the
LLM-based scoring from matcher.py. This demonstrates understanding of
traditional NLP techniques alongside modern LLM approaches.

How TF-IDF Works:
    1. TF (Term Frequency): How often a word appears in a document.
       Example: "Python" appears 5 times in resume -> high TF
    2. IDF (Inverse Document Frequency): How rare a word is across
       all documents. "the" appears everywhere -> low IDF.
       "Kubernetes" is rare -> high IDF.
    3. TF-IDF = TF * IDF -> words that are frequent in a document
       BUT rare across all documents get the highest score.

How Cosine Similarity Works:
    Converts documents to vectors in TF-IDF space, then measures the
    angle between them. cos(0°) = 1.0 (identical), cos(90°) = 0.0 (unrelated).
    Example: resume_vector = [0.5, 0.3, 0.8], jd_vector = [0.4, 0.2, 0.9]
    -> cosine_similarity ≈ 0.98 (very similar)

Why TF-IDF as Baseline (and not just LLM):
    - Provides an independent, deterministic score (no API calls)
    - Zero cost and zero latency (runs locally in milliseconds)
    - Transparent: exact words contributing to the score are visible
    - Complementary to LLM: TF-IDF catches keyword overlap, LLM catches
      semantic meaning (e.g., "ML engineer" ≈ "machine learning specialist")

Example Usage:
    >>> from similarity_scorer import SimilarityScorer
    >>> scorer = SimilarityScorer()
    >>> score = scorer.compute_similarity(parsed_resume, parsed_job)
    >>> print(f"TF-IDF Similarity: {score:.2f}")  # 0.67

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# IMPORTS
# ============================================================================

import re        # Regular expressions for text preprocessing
from typing import Dict, List, Any, Optional, Tuple  # Type hints

# scikit-learn: Industry-standard ML library for TF-IDF and cosine similarity
# TfidfVectorizer converts text to TF-IDF vectors
# cosine_similarity computes similarity between vectors
from sklearn.feature_extraction.text import TfidfVectorizer  # TF-IDF vectorization
from sklearn.metrics.pairwise import cosine_similarity  # Cosine similarity computation

# Import utility functions for logging
from utils import setup_logger

# Create a module-level logger for similarity scoring
logger = setup_logger("similarity_scorer")


# ============================================================================
# CLASS: SimilarityScorer
# ============================================================================
class SimilarityScorer:
    """
    Computes TF-IDF cosine similarity between resumes and job descriptions.

    This class provides a non-LLM baseline similarity score that can be
    combined with LLM scores for hybrid evaluation. It also provides
    detailed feature analysis showing which keywords contribute most.

    Attributes:
        vectorizer (TfidfVectorizer): Configured TF-IDF vectorizer.
        feature_names (list): List of vocabulary terms after fitting.

    Example:
        >>> scorer = SimilarityScorer()
        >>> result = scorer.compute_similarity(resume_data, job_data)
        >>> print(result["overall_similarity"])  # 0.67
        >>> print(result["skills_similarity"])  # 0.82
    """

    def __init__(self):
        """
        Initialize the SimilarityScorer with a configured TF-IDF vectorizer.

        The vectorizer is configured with:
        - ngram_range=(1, 2): Captures both single words and two-word phrases
          Example: "machine learning" is captured as a bigram, not just "machine" + "learning"
        - max_features=5000: Limits vocabulary to top 5000 terms by frequency
        - stop_words='english': Removes common words like "the", "is", "and"
        - sublinear_tf=True: Uses log(1 + TF) instead of raw TF to dampen
          the effect of very frequent terms

        Example:
            >>> scorer = SimilarityScorer()
        """
        # Configure the TF-IDF vectorizer for resume/JD comparison
        # ngram_range=(1,2) captures both unigrams ("Python") and bigrams ("machine learning")
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),       # Capture unigrams and bigrams
            max_features=5000,         # Limit vocabulary size to top 5000 terms
            stop_words='english',      # Remove common English stop words
            sublinear_tf=True,         # Use log(1+TF) for term frequency dampening
            lowercase=True,            # Convert all text to lowercase for consistency
        )

        # Will store feature names (vocabulary) after fitting
        self.feature_names = []

        # Log initialization
        logger.info("SimilarityScorer initialized with TF-IDF vectorizer")

    def _extract_text_from_resume(self, resume_data: Dict[str, Any]) -> str:
        """
        Flatten a parsed resume dictionary into a single text string for TF-IDF.

        Extracts key fields from the structured resume JSON and concatenates
        them into a single string that captures the candidate's profile.

        Args:
            resume_data (Dict): Parsed resume data from resume_parser.
                                Example: {"name": "John", "skills": ["Python"], ...}

        Returns:
            str: Concatenated text representation of the resume.

        Example:
            >>> text = scorer._extract_text_from_resume({"skills": ["Python", "SQL"]})
            >>> print(text)  # "Python SQL ..."
        """
        # Collect text parts from different resume sections
        parts = []

        # Add skills (most important for matching)
        # Example: ["Python", "Machine Learning", "SQL"] -> "Python Machine Learning SQL"
        skills = resume_data.get("skills", [])
        if skills:
            parts.append(" ".join(skills))

        # Add professional summary
        # Example: "Senior data scientist with 5 years experience..."
        summary = resume_data.get("summary", "")
        if summary:
            parts.append(summary)

        # Add experience details (titles, responsibilities)
        # Example: [{"title": "Data Scientist", "responsibilities": [...]}]
        for exp in resume_data.get("experience", []):
            if exp.get("title"):
                parts.append(exp["title"])
            # Add responsibilities as text
            for resp in exp.get("responsibilities", []):
                parts.append(resp)

        # Add education fields
        # Example: [{"degree": "M.Tech", "field": "Computer Science"}]
        for edu in resume_data.get("education", []):
            if edu.get("degree"):
                parts.append(edu["degree"])
            if edu.get("field"):
                parts.append(edu["field"])

        # Add certifications
        # Example: ["AWS Certified", "PMP"]
        certs = resume_data.get("certifications", [])
        if certs:
            parts.append(" ".join(certs))

        # Add project technologies
        # Example: [{"technologies": ["TensorFlow", "Docker"]}]
        for proj in resume_data.get("projects", []):
            for tech in proj.get("technologies", []):
                parts.append(tech)

        # Add soft skills
        # Example: ["Leadership", "Communication"]
        soft_skills = resume_data.get("soft_skills", [])
        if soft_skills:
            parts.append(" ".join(soft_skills))

        # Join all parts with spaces and return
        return " ".join(parts)

    def _extract_text_from_job(self, job_data: Dict[str, Any]) -> str:
        """
        Flatten a parsed job description dictionary into a single text string.

        Extracts key requirements from the structured JD JSON and concatenates
        them for TF-IDF comparison against resume text.

        Args:
            job_data (Dict): Parsed job description from job_parser.
                             Example: {"required_skills": ["Python"], ...}

        Returns:
            str: Concatenated text representation of the job requirements.

        Example:
            >>> text = scorer._extract_text_from_job({"required_skills": ["Python"]})
            >>> print(text)  # "Python ..."
        """
        # Collect text parts from different JD sections
        parts = []

        # Add job title
        title = job_data.get("job_title", "")
        if title:
            parts.append(title)

        # Add summary
        summary = job_data.get("summary", "")
        if summary:
            parts.append(summary)

        # Add required skills (highest importance)
        req_skills = job_data.get("required_skills", [])
        if req_skills:
            # Repeat required skills to increase their TF-IDF weight
            parts.append(" ".join(req_skills))
            parts.append(" ".join(req_skills))  # Double weight for required skills

        # Add preferred skills
        pref_skills = job_data.get("preferred_skills", [])
        if pref_skills:
            parts.append(" ".join(pref_skills))

        # Add responsibilities
        for resp in job_data.get("responsibilities", []):
            parts.append(resp)

        # Add domain keywords
        keywords = job_data.get("domain_keywords", [])
        if keywords:
            parts.append(" ".join(keywords))

        # Add required certifications
        req_certs = job_data.get("required_certifications", [])
        if req_certs:
            parts.append(" ".join(req_certs))

        # Add soft skills required
        soft_skills = job_data.get("soft_skills_required", [])
        if soft_skills:
            parts.append(" ".join(soft_skills))

        # Add education requirements
        req_edu = job_data.get("required_education", {})
        if isinstance(req_edu, dict):
            if req_edu.get("minimum_degree"):
                parts.append(req_edu["minimum_degree"])
            for field in req_edu.get("preferred_fields", []):
                parts.append(field)

        # Join all parts with spaces and return
        return " ".join(parts)

    def compute_similarity(
        self,
        resume_data: Dict[str, Any],
        job_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Compute TF-IDF cosine similarity between a resume and job description.

        Generates multiple similarity scores:
        1. Overall similarity: Full resume text vs full JD text
        2. Skills similarity: Resume skills vs JD required skills
        3. Experience similarity: Resume experience text vs JD responsibilities

        Args:
            resume_data (Dict): Parsed resume data from resume_parser.
            job_data (Dict): Parsed job description data from job_parser.

        Returns:
            Dict with keys:
                - overall_similarity (float): 0.0 to 1.0
                - skills_similarity (float): 0.0 to 1.0
                - experience_similarity (float): 0.0 to 1.0
                - top_matching_terms (List[str]): Top matching keywords
                - similarity_percentage (float): Overall * 100

        Example:
            >>> result = scorer.compute_similarity(resume, job)
            >>> print(result["overall_similarity"])  # 0.67
            >>> print(result["skills_similarity"])  # 0.82
            >>> print(result["top_matching_terms"])  # ["python", "machine learning"]
        """
        try:
            # Extract text from structured data
            resume_text = self._extract_text_from_resume(resume_data)
            job_text = self._extract_text_from_job(job_data)

            # Compute overall similarity
            overall_sim = self._compute_cosine_similarity(resume_text, job_text)

            # Compute skills-specific similarity
            resume_skills = " ".join(resume_data.get("skills", []))
            job_skills = " ".join(
                job_data.get("required_skills", []) +
                job_data.get("preferred_skills", [])
            )
            skills_sim = self._compute_cosine_similarity(resume_skills, job_skills)

            # Compute experience-specific similarity
            resume_exp_text = " ".join([
                resp
                for exp in resume_data.get("experience", [])
                for resp in exp.get("responsibilities", [])
            ])
            job_resp_text = " ".join(job_data.get("responsibilities", []))
            exp_sim = self._compute_cosine_similarity(resume_exp_text, job_resp_text)

            # Find top matching terms between resume and JD
            top_terms = self._find_top_matching_terms(resume_text, job_text, top_n=10)

            # Build result dictionary
            result = {
                "overall_similarity": round(overall_sim, 4),
                "skills_similarity": round(skills_sim, 4),
                "experience_similarity": round(exp_sim, 4),
                "top_matching_terms": top_terms,
                "similarity_percentage": round(overall_sim * 100, 1),
            }

            # Log the result
            candidate_name = resume_data.get("name", "Unknown")
            logger.info(
                f"TF-IDF similarity for {candidate_name}: "
                f"overall={overall_sim:.3f}, skills={skills_sim:.3f}, "
                f"experience={exp_sim:.3f}"
            )

            return result

        except Exception as e:
            # Log error and return zero scores
            logger.error(f"Error computing similarity: {str(e)}")
            return {
                "overall_similarity": 0.0,
                "skills_similarity": 0.0,
                "experience_similarity": 0.0,
                "top_matching_terms": [],
                "similarity_percentage": 0.0,
            }

    def _compute_cosine_similarity(self, text_a: str, text_b: str) -> float:
        """
        Compute cosine similarity between two text strings using TF-IDF.

        Steps:
        1. Fit TF-IDF vectorizer on both texts
        2. Transform both texts to TF-IDF vectors
        3. Compute cosine similarity between the two vectors

        Args:
            text_a (str): First text (e.g., resume text).
            text_b (str): Second text (e.g., job description text).

        Returns:
            float: Cosine similarity score between 0.0 and 1.0.

        Example:
            >>> sim = scorer._compute_cosine_similarity("Python Java", "Python SQL")
            >>> print(sim)  # ~0.5 (one shared term out of three)
        """
        # Handle empty texts
        if not text_a.strip() or not text_b.strip():
            return 0.0

        try:
            # Create a fresh vectorizer for this comparison
            # We use a new instance to avoid vocabulary contamination
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                stop_words='english',
                sublinear_tf=True,
                lowercase=True,
            )

            # Fit and transform both texts into TF-IDF vectors
            # fit_transform creates the vocabulary from both texts and converts them
            # Result: 2 x N sparse matrix where N = vocabulary size
            tfidf_matrix = vectorizer.fit_transform([text_a, text_b])

            # Compute cosine similarity between the two vectors
            # cosine_similarity returns a 2x2 matrix; [0][1] is the similarity
            # between text_a (row 0) and text_b (row 1)
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]

            # Return the similarity score (clamped between 0 and 1)
            return max(0.0, min(1.0, float(similarity)))

        except Exception as e:
            logger.debug(f"Cosine similarity computation error: {str(e)}")
            return 0.0

    def _find_top_matching_terms(
        self,
        text_a: str,
        text_b: str,
        top_n: int = 10
    ) -> List[str]:
        """
        Find the top N terms that contribute most to similarity between two texts.

        Uses TF-IDF weights to identify which terms are most important in BOTH
        texts — these are the key matching keywords.

        Args:
            text_a (str): First text.
            text_b (str): Second text.
            top_n (int): Number of top terms to return. Default: 10.

        Returns:
            List[str]: Top matching terms sorted by combined TF-IDF weight.

        Example:
            >>> terms = scorer._find_top_matching_terms(resume_text, job_text, 5)
            >>> print(terms)  # ["python", "machine learning", "sql", "aws", "docker"]
        """
        if not text_a.strip() or not text_b.strip():
            return []

        try:
            # Create and fit vectorizer
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                stop_words='english',
                sublinear_tf=True,
                lowercase=True,
            )

            # Fit and transform
            tfidf_matrix = vectorizer.fit_transform([text_a, text_b])

            # Get feature names (vocabulary terms)
            feature_names = vectorizer.get_feature_names_out()

            # Get TF-IDF weights for both texts
            weights_a = tfidf_matrix[0].toarray()[0]  # Resume weights
            weights_b = tfidf_matrix[1].toarray()[0]  # JD weights

            # Find terms that are present in BOTH texts (non-zero in both)
            # Compute combined weight as the product of both weights
            combined_weights = {}
            for i, term in enumerate(feature_names):
                if weights_a[i] > 0 and weights_b[i] > 0:
                    # Product of weights rewards terms important in both docs
                    combined_weights[term] = weights_a[i] * weights_b[i]

            # Sort by combined weight (descending) and return top N
            sorted_terms = sorted(combined_weights.items(), key=lambda x: x[1], reverse=True)

            return [term for term, weight in sorted_terms[:top_n]]

        except Exception as e:
            logger.debug(f"Error finding top matching terms: {str(e)}")
            return []

    def compute_batch_similarity(
        self,
        parsed_resumes: List[Dict[str, Any]],
        job_data: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Compute TF-IDF similarity for multiple candidates against a job description.

        Args:
            parsed_resumes (List[Dict]): List of parsed resume dictionaries.
            job_data (Dict): Parsed job description.

        Returns:
            List[Dict]: List of similarity results, one per candidate.

        Example:
            >>> results = scorer.compute_batch_similarity(resumes, job)
            >>> for r in results:
            ...     print(f"{r['name']}: {r['similarity_percentage']:.1f}%")
        """
        results = []

        for resume_data in parsed_resumes:
            # Compute similarity for this candidate
            sim_result = self.compute_similarity(resume_data, job_data)

            # Add candidate name to the result
            sim_result["name"] = resume_data.get("name", "Unknown")

            results.append(sim_result)

        # Sort by overall similarity descending
        results.sort(key=lambda x: x["overall_similarity"], reverse=True)

        # Log batch summary
        logger.info(f"Computed TF-IDF similarity for {len(results)} candidates")

        return results
