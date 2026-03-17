"""
matcher.py - Candidate-Job Matching Module for CV Sorting using LLMs
=====================================================================
This module implements the core matching logic between parsed resumes
and parsed job descriptions using LLM-based evaluation.

The matcher uses Llama 3.3 70B by Meta via Groq (LLM 2) to perform multi-dimensional
assessment of how well each candidate fits a specific job requirement.

Matching Dimensions (6 total, scored 0-10 each):
    1. Technical Skills Match (weight: 30%)
    2. Experience Relevance (weight: 25%)
    3. Education Alignment (weight: 15%)
    4. Domain Knowledge (weight: 15%)
    5. Certifications & Training (weight: 8%)
    6. Soft Skills & Leadership (weight: 7%)

Why Llama 3.3 70B for Matching (not Gemini):
    - 70B parameters = deep multi-criteria reasoning across 6 dimensions
    - GQA architecture = fast inference (~0.8s/call) via Groq's LPU hardware
    - Meta's RLHF excels at analytical/comparative evaluation tasks
    - Different provider (Meta/Groq vs Google) = independent evaluation
    - Dense transformer activates ALL 70B params per token = deeper reasoning

Architecture:
    CandidateJobMatcher class orchestrates the matching:
    1. Takes parsed resume (JSON) + parsed job description (JSON)
    2. Builds a structured prompt with both inputs
    3. Sends to Llama 3.3 70B (Meta) via Groq for multi-dimensional scoring
    4. Parses response and calculates weighted scores
    5. Returns detailed match result with scores + explanations

Example Usage:
    >>> from matcher import CandidateJobMatcher
    >>> matcher = CandidateJobMatcher(llama_engine=llama)
    >>> match = matcher.match_candidate(parsed_resume, parsed_job)
    >>> print(match["weighted_score"])  # 78.5
    >>> print(match["recommendation"])  # "GOOD_FIT"

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# IMPORTS
# ============================================================================

import json       # JSON encoding for prompt construction and response parsing
import time       # Time utilities for measuring matching duration
from typing import Optional, Dict, List, Any, Tuple  # Type hints for function signatures

# Import configuration: prompt templates, scoring weights, and labels
from config import PROMPTS, SCORING_WEIGHTS, SCORING_LABELS

# Import utility functions for logging and JSON parsing
from utils import (
    setup_logger,       # Create a named logger for this module
    safe_json_parse,    # Parse JSON with fallback strategies
    truncate_text,      # Truncate long text for logging
    format_score,       # Format scores with visual bars
)

# Import the LLM engine base class for type hints
from llm_engine import LLMEngine  # Abstract base class for LLM engines

# Create a module-level logger for matching operations
logger = setup_logger("matcher")


# ============================================================================
# CLASS: CandidateJobMatcher
# ============================================================================
class CandidateJobMatcher:
    """
    Matches candidate resumes against job descriptions using LLM evaluation.

    Uses Llama 3.3 70B (Meta) via Groq to assess multi-dimensional
    fit between a candidate's parsed resume and a parsed job description.
    Generates scores for each evaluation dimension along with detailed explanations.

    Attributes:
        llm_engine (LLMEngine): Llama 3.3 70B engine for matching evaluation.
        scoring_weights (Dict): Weights for each scoring dimension.
        match_count (int): Counter of successful matches performed.

    Example:
        >>> from llm_engine import create_engine
        >>> llama = create_engine("groq_llama", api_key="gsk_xxx")
        >>> matcher = CandidateJobMatcher(llama_engine=llama)
        >>> result = matcher.match_candidate(resume_data, job_data)
        >>> print(f"Score: {result['weighted_score']:.1f}%")
        # "Score: 78.5%"
    """

    def __init__(self, llama_engine: LLMEngine):
        """
        Initialize the matcher with a Llama 3.3 70B engine and scoring configuration.

        Args:
            llama_engine (LLMEngine): An initialized Llama 3.3 70B engine instance.
                                       Example: create_engine("groq_llama", api_key="gsk_xxx")

        Example:
            >>> llama = create_engine("groq_llama", api_key="gsk_xxx")
            >>> matcher = CandidateJobMatcher(llama_engine=llama)
        """
        # Store the Llama engine for making LLM matching calls
        self.llm_engine = llama_engine

        # Store scoring weights from configuration
        # Example: {"skills": 0.30, "experience": 0.25, ...}
        self.scoring_weights = SCORING_WEIGHTS

        # Initialize match counter
        self.match_count = 0

        # Log initialization
        logger.info(f"CandidateJobMatcher initialized with {llama_engine.__class__.__name__}")
        logger.info(f"Scoring dimensions: {len(self.scoring_weights)}")
        logger.info(f"Weights: {self.scoring_weights}")

    def match_candidate(
        self,
        resume_data: Dict[str, Any],
        job_data: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Match a single candidate's resume against a job description.

        Sends both the parsed resume and job description to Llama 3.3 70B for
        multi-dimensional evaluation. Returns scores, explanations,
        strengths, gaps, and an overall recommendation.

        Args:
            resume_data (Dict): Parsed resume data from ResumeParser.
                                Example: {"name": "John", "skills": ["Python", "ML"], ...}
            job_data (Dict): Parsed job description from JobParser.
                             Example: {"job_title": "SWE", "required_skills": ["Python"], ...}

        Returns:
            Optional[Dict[str, Any]]: Match result dictionary containing:
                - name (str): Candidate's name
                - scores (Dict): Per-dimension scores (0-10 each)
                - weighted_score (float): Overall weighted score (0-100)
                - explanations (Dict): Per-dimension explanations
                - strengths (List): Key strengths identified
                - gaps (List): Key gaps identified
                - recommendation (str): STRONG_FIT / GOOD_FIT / MODERATE_FIT / etc.
                - overall_summary (str): Brief overall assessment
                Returns None if matching fails.

        Example:
            >>> result = matcher.match_candidate(resume, job)
            >>> print(f"Candidate: {result['name']}")
            # "Candidate: John Doe"
            >>> print(f"Overall Score: {result['weighted_score']:.1f}%")
            # "Overall Score: 78.5%"
            >>> print(f"Skills Score: {result['scores']['skills']}/10")
            # "Skills Score: 8/10"
            >>> print(f"Recommendation: {result['recommendation']}")
            # "Recommendation: GOOD_FIT"
        """
        # Record start time for performance tracking
        start_time = time.time()

        # Get candidate name for logging (with fallback for missing name)
        candidate_name = resume_data.get("name", "Unknown Candidate")

        # Get job title for logging
        job_title = job_data.get("job_title", "Unknown Position")

        # Log the matching operation
        logger.info(f"Matching '{candidate_name}' against '{job_title}'")

        # ---- STEP 1: Prepare data for the prompt ----
        # Create clean copies of resume and job data without internal metadata
        # The _metadata field is for internal tracking and shouldn't go to the LLM
        resume_for_prompt = self._prepare_data_for_prompt(resume_data)
        job_for_prompt = self._prepare_data_for_prompt(job_data)

        # ---- STEP 2: Build the matching prompt ----
        # Insert the JSON data into the matching prompt template
        # PROMPTS["matching"] has placeholders {resume_json} and {job_json}
        matching_prompt = PROMPTS["matching"].format(
            resume_json=json.dumps(resume_for_prompt, indent=2, default=str),  # Pretty JSON
            job_json=json.dumps(job_for_prompt, indent=2, default=str)          # Pretty JSON
        )

        # ---- STEP 3: Call Qwen3 for evaluation ----
        logger.info(f"Sending match request to Qwen3 for: {candidate_name}")
        llm_response = self.llm_engine.generate(matching_prompt)

        # Check if the LLM call was successful
        if llm_response is None:
            logger.error(f"Qwen3 matching failed for {candidate_name}: No response")
            return None

        # ---- STEP 4: Parse the JSON response ----
        match_result = safe_json_parse(llm_response)

        # Check if JSON parsing succeeded
        if match_result is None:
            logger.error(f"JSON parsing failed for match result of {candidate_name}")
            logger.debug(f"Raw response: {truncate_text(llm_response, 500)}")
            return None

        # ---- STEP 5: Validate and calculate weighted score ----
        # Extract and validate scores from the LLM response
        validated_result = self._validate_and_calculate(
            match_result=match_result,
            candidate_name=candidate_name,
            job_title=job_title
        )

        # Calculate elapsed time
        elapsed = time.time() - start_time

        # Increment match counter
        self.match_count += 1

        # Log successful matching
        logger.info(
            f"Match complete for '{candidate_name}' in {elapsed:.2f}s | "
            f"Weighted Score: {validated_result['weighted_score']:.1f}% | "
            f"Recommendation: {validated_result['recommendation']}"
        )

        # Return the complete match result
        return validated_result

    def _prepare_data_for_prompt(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Prepare parsed data for inclusion in LLM prompt.

        Removes internal metadata fields (prefixed with _) that are for
        internal tracking and shouldn't be sent to the LLM. This keeps
        the prompt clean and focused on actual resume/job content.

        Args:
            data (Dict): Parsed resume or job data (may contain _metadata).
                         Example: {"name": "John", "_metadata": {"source": "..."}}

        Returns:
            Dict[str, Any]: Clean copy without internal metadata fields.
                            Example: {"name": "John"}

        Example:
            >>> data = {"name": "John", "skills": ["Python"], "_metadata": {...}}
            >>> clean = matcher._prepare_data_for_prompt(data)
            >>> print(clean)  # {"name": "John", "skills": ["Python"]}
            >>> "_metadata" in clean  # False
        """
        # Create a new dictionary excluding keys that start with underscore
        # Underscore-prefixed keys are internal metadata (e.g., _metadata)
        clean_data = {
            key: value
            for key, value in data.items()
            if not key.startswith("_")  # Exclude internal fields like _metadata
        }

        # Return the cleaned data
        return clean_data

    def _validate_and_calculate(
        self,
        match_result: Dict[str, Any],
        candidate_name: str,
        job_title: str
    ) -> Dict[str, Any]:
        """
        Validate LLM scores and calculate the weighted overall score.

        Takes the raw match result from the LLM, validates each dimension
        score (ensuring 0-10 range), and computes the weighted average
        using the configured scoring weights.

        Weighted Score Formula:
            weighted = Σ (dimension_score × dimension_weight) / 10 × 100
            Example: (8×0.30 + 7×0.25 + 9×0.15 + 6×0.15 + 5×0.08 + 7×0.07) / 10 × 100
                   = (2.4 + 1.75 + 1.35 + 0.9 + 0.4 + 0.49) / 10 × 100
                   = 7.29 / 10 × 100 = 72.9%

        Args:
            match_result (Dict): Raw match result from LLM with scores and explanations.
            candidate_name (str): Candidate's name for the result.
            job_title (str): Job title for the result.

        Returns:
            Dict[str, Any]: Validated result with weighted score calculated.

        Example:
            >>> raw = {"scores": {"skills": 8, "experience": 7, ...}, ...}
            >>> result = matcher._validate_and_calculate(raw, "John", "SWE")
            >>> print(result["weighted_score"])  # 72.9
        """
        # Extract scores dictionary from the match result
        # Default to empty dict if scores key is missing
        raw_scores = match_result.get("scores", {})

        # Validate each dimension score: ensure it's a number between 0 and 10
        validated_scores = {}
        for dimension, weight in self.scoring_weights.items():
            # Get the raw score for this dimension
            raw_score = raw_scores.get(dimension, 0)

            # Try to convert to float (LLM might return string "8" or int 8)
            try:
                score = float(raw_score)
            except (ValueError, TypeError):
                # If conversion fails, default to 0
                logger.warning(f"Invalid score for {dimension}: {raw_score}. Defaulting to 0.")
                score = 0.0

            # Clamp the score to the valid range [0, 10]
            # max(0, min(10, score)) ensures: score < 0 -> 0, score > 10 -> 10
            score = max(0.0, min(10.0, score))

            # Store the validated score
            validated_scores[dimension] = score

        # ---- Calculate weighted overall score ----
        # Formula: weighted_sum = Σ (score_i × weight_i)
        # Then convert to percentage: (weighted_sum / 10) × 100
        weighted_sum = 0.0

        # Iterate through each dimension and accumulate weighted scores
        for dimension, weight in self.scoring_weights.items():
            # Get this dimension's validated score
            dimension_score = validated_scores.get(dimension, 0)

            # Multiply score by weight and add to running total
            # Example: skills_score=8, skills_weight=0.30 -> 8 * 0.30 = 2.40
            weighted_sum += dimension_score * weight

        # Convert to percentage (0-100 scale)
        # weighted_sum is on 0-10 scale (max = 10 * sum_of_weights = 10 * 1.0 = 10)
        # Divide by 10 and multiply by 100 to get percentage
        weighted_score = (weighted_sum / 10.0) * 100.0

        # Round to 2 decimal places for clean display
        weighted_score = round(weighted_score, 2)

        # ---- Extract explanations with defaults ----
        # Get explanations for each dimension (LLM should provide these)
        raw_explanations = match_result.get("explanations", {})

        # Build validated explanations dict with defaults for missing dimensions
        validated_explanations = {}
        for dimension in self.scoring_weights.keys():
            # Get explanation for this dimension, default to "No explanation provided"
            explanation = raw_explanations.get(dimension, "No detailed explanation provided.")
            validated_explanations[dimension] = explanation

        # ---- Extract other match result fields ----
        # Overall summary (2-3 sentence assessment)
        overall_summary = match_result.get(
            "overall_summary",
            "No overall summary available."
        )

        # Strengths list (key positive attributes)
        strengths = match_result.get("strengths", [])
        # Ensure strengths is a list
        if not isinstance(strengths, list):
            strengths = [str(strengths)] if strengths else []

        # Gaps list (key areas where candidate falls short)
        gaps = match_result.get("gaps", [])
        # Ensure gaps is a list
        if not isinstance(gaps, list):
            gaps = [str(gaps)] if gaps else []

        # Recommendation (STRONG_FIT, GOOD_FIT, MODERATE_FIT, WEAK_FIT, NOT_RECOMMENDED)
        recommendation = match_result.get("recommendation", "MODERATE_FIT")

        # Validate recommendation is one of the expected values
        valid_recommendations = [
            "STRONG_FIT", "GOOD_FIT", "MODERATE_FIT", "WEAK_FIT", "NOT_RECOMMENDED"
        ]
        if recommendation not in valid_recommendations:
            # Default to deriving recommendation from weighted score
            recommendation = self._derive_recommendation(weighted_score)

        # ---- Build the final match result dictionary ----
        result = {
            "name": candidate_name,                 # Candidate's name
            "job_title": job_title,                 # Job title matched against
            "scores": validated_scores,             # Per-dimension scores (0-10)
            "weighted_score": weighted_score,        # Overall weighted score (0-100)
            "explanations": validated_explanations,  # Per-dimension explanations
            "overall_summary": overall_summary,      # Brief overall assessment
            "strengths": strengths,                  # Key strengths
            "gaps": gaps,                            # Key gaps
            "recommendation": recommendation,        # Fit recommendation
        }

        # Return the complete validated result
        return result

    def _derive_recommendation(self, weighted_score: float) -> str:
        """
        Derive a recommendation label from the weighted score.

        Used as a fallback when the LLM doesn't provide a valid recommendation
        string. Maps score ranges to recommendation labels.

        Score Mapping:
            80-100% -> STRONG_FIT     (Exceptional candidate, exceeds requirements)
            65-79%  -> GOOD_FIT       (Strong candidate, meets most requirements)
            50-64%  -> MODERATE_FIT   (Decent candidate, some gaps)
            35-49%  -> WEAK_FIT       (Significant gaps, may not meet requirements)
            0-34%   -> NOT_RECOMMENDED (Critical requirements missing)

        Args:
            weighted_score (float): Overall weighted score (0-100).
                                    Example: 78.5

        Returns:
            str: Recommendation label.
                 Example: "GOOD_FIT" for score 78.5

        Example:
            >>> matcher._derive_recommendation(85.0)  # "STRONG_FIT"
            >>> matcher._derive_recommendation(72.3)  # "GOOD_FIT"
            >>> matcher._derive_recommendation(55.0)  # "MODERATE_FIT"
            >>> matcher._derive_recommendation(40.0)  # "WEAK_FIT"
            >>> matcher._derive_recommendation(20.0)  # "NOT_RECOMMENDED"
        """
        # Check score against thresholds (from highest to lowest)
        if weighted_score >= 80:
            return "STRONG_FIT"       # 80%+ = Exceptional match

        elif weighted_score >= 65:
            return "GOOD_FIT"         # 65-79% = Strong match

        elif weighted_score >= 50:
            return "MODERATE_FIT"     # 50-64% = Moderate match

        elif weighted_score >= 35:
            return "WEAK_FIT"         # 35-49% = Weak match

        else:
            return "NOT_RECOMMENDED"  # Below 35% = Not recommended

    def match_all_candidates(
        self,
        parsed_resumes: List[Dict[str, Any]],
        parsed_job: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Match all parsed resumes against a single job description.

        Iterates through the list of parsed resumes and matches each one
        against the given job description. Returns a list of match results
        for all successfully matched candidates.

        Args:
            parsed_resumes (List[Dict]): List of parsed resume dictionaries.
                                         Example: [{"name": "Alice", ...}, {"name": "Bob", ...}]
            parsed_job (Dict): Parsed job description dictionary.
                               Example: {"job_title": "SWE", "required_skills": [...], ...}

        Returns:
            List[Dict[str, Any]]: List of match results for all candidates.
                                   Each entry contains scores, explanations, etc.

        Example:
            >>> resumes = [alice_resume, bob_resume, charlie_resume]
            >>> job = parsed_job_description
            >>> matches = matcher.match_all_candidates(resumes, job)
            >>> for m in matches:
            ...     print(f"{m['name']}: {m['weighted_score']:.1f}%")
            # "Alice Smith: 85.2%"
            # "Bob Johnson: 72.1%"
            # "Charlie Brown: 61.8%"
        """
        # Initialize list to collect match results
        match_results = []

        # Get total count for progress tracking
        total = len(parsed_resumes)

        # Get job title for display
        job_title = parsed_job.get("job_title", "Unknown Position")

        # Log the start of batch matching
        logger.info(f"Starting batch matching: {total} candidates for '{job_title}'")

        # Print header for progress display
        print(f"\n{'='*70}")
        print(f"  Matching {total} candidates against: {job_title}")
        print(f"{'='*70}")

        # Iterate through each parsed resume
        for index, resume in enumerate(parsed_resumes, start=1):
            # Get candidate name for display
            name = resume.get("name", f"Candidate {index}")

            # Print progress
            print(f"\n  [{index}/{total}] Evaluating: {name}")

            # Perform the matching
            result = self.match_candidate(resume, parsed_job)

            # Check if matching was successful
            if result is not None:
                # Add to results list
                match_results.append(result)

                # Print brief result
                print(f"  [{index}/{total}] ✓ {name}: "
                      f"Score={result['weighted_score']:.1f}% | "
                      f"Rec={result['recommendation']}")
            else:
                # Matching failed for this candidate
                print(f"  [{index}/{total}] ✗ {name}: Matching failed")

        # Log batch matching summary
        logger.info(
            f"Batch matching complete: {len(match_results)}/{total} successful"
        )

        # Return all match results
        return match_results

    def get_matching_stats(self) -> Dict[str, Any]:
        """
        Get statistics about matching operations performed.

        Returns:
            Dict[str, Any]: Matching statistics including count and LLM usage.

        Example:
            >>> stats = matcher.get_matching_stats()
            >>> print(stats["match_count"])  # 5
            >>> print(stats["llm_stats"]["total_time_seconds"])  # 25.3
        """
        return {
            "match_count": self.match_count,           # Number of successful matches
            "scoring_dimensions": len(self.scoring_weights),  # Number of dimensions
            "llm_stats": self.llm_engine.get_stats(),  # LLM usage statistics
        }
