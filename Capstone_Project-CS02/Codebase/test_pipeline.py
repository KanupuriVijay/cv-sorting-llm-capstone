"""
test_pipeline.py - Unit Tests for CV Sorting Pipeline
======================================================
This module contains unit tests for the core pipeline components:
    1. Config tests: Verify configuration constants are valid
    2. Utils tests: Test file validation, text cleaning, JSON parsing
    3. Similarity scorer tests: Test TF-IDF similarity computation
    4. Scoring tests: Verify scoring weight calculations

Tests are designed to run WITHOUT API keys (no LLM calls).
They validate the deterministic, non-LLM parts of the pipeline.

Run tests:
    python test_pipeline.py
    OR
    python -m pytest test_pipeline.py -v

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# IMPORTS
# ============================================================================

import unittest   # Python's built-in unit testing framework
import json       # JSON parsing for test data
import os         # File path operations
import sys        # System utilities
import tempfile   # Temporary file creation for test files

# Import modules under test
from config import (
    LLM_CONFIG, SCORING_WEIGHTS, SCORING_LABELS,
    SUPPORTED_RESUME_FORMATS, SUPPORTED_JD_FORMATS,
    VALIDATION, OUTPUT_CONFIG, PROMPTS
)
from utils import (
    clean_text, safe_json_parse, validate_resume_text,
    format_score, format_time_elapsed, truncate_text
)
from similarity_scorer import SimilarityScorer


# ============================================================================
# TEST CLASS 1: Configuration Tests
# ============================================================================
class TestConfig(unittest.TestCase):
    """
    Test suite for configuration module (config.py).

    Verifies that all configuration constants are properly defined,
    have correct types, and satisfy business rules (e.g., weights sum to 1.0).

    Example:
        >>> python -m pytest test_pipeline.py::TestConfig -v
    """

    def test_llm_config_has_two_models(self):
        """Verify that exactly 2 LLM models are configured (Gemini + Llama)."""
        # We require exactly 2 LLMs from different providers
        self.assertEqual(len(LLM_CONFIG), 2, "Expected exactly 2 LLM configurations")

    def test_gemini_flash_config_exists(self):
        """Verify Gemini 2.5 Flash configuration is present."""
        self.assertIn("gemini_flash", LLM_CONFIG, "Missing gemini_flash config")
        gemini_config = LLM_CONFIG["gemini_flash"]
        self.assertEqual(gemini_config["model_name"], "gemini-2.5-flash")
        self.assertIn("temperature", gemini_config)
        self.assertIn("max_tokens", gemini_config)

    def test_groq_llama_config_exists(self):
        """Verify Groq Llama 3.3 70B configuration is present."""
        self.assertIn("groq_llama", LLM_CONFIG, "Missing groq_llama config")
        llama_config = LLM_CONFIG["groq_llama"]
        self.assertEqual(llama_config["model_name"], "llama-3.3-70b-versatile")
        self.assertIn("temperature", llama_config)
        self.assertIn("max_tokens", llama_config)

    def test_temperature_range(self):
        """Verify temperature values are within valid range (0.0 to 2.0)."""
        for model_name, config in LLM_CONFIG.items():
            temp = config.get("temperature", 0)
            self.assertGreaterEqual(temp, 0.0,
                f"{model_name} temperature {temp} is below 0.0")
            self.assertLessEqual(temp, 2.0,
                f"{model_name} temperature {temp} is above 2.0")

    def test_scoring_weights_sum_to_one(self):
        """Verify that all scoring dimension weights sum to exactly 1.0."""
        total = sum(SCORING_WEIGHTS.values())
        self.assertAlmostEqual(total, 1.0, places=2,
            msg=f"Scoring weights sum to {total}, expected 1.0")

    def test_scoring_weights_all_positive(self):
        """Verify all scoring weights are positive numbers."""
        for dimension, weight in SCORING_WEIGHTS.items():
            self.assertGreater(weight, 0,
                f"Weight for {dimension} is not positive: {weight}")

    def test_six_scoring_dimensions(self):
        """Verify exactly 6 scoring dimensions are defined."""
        self.assertEqual(len(SCORING_WEIGHTS), 6,
            f"Expected 6 scoring dimensions, got {len(SCORING_WEIGHTS)}")

    def test_scoring_labels_match_weights(self):
        """Verify scoring labels exist for every scoring dimension."""
        for dimension in SCORING_WEIGHTS:
            self.assertIn(dimension, SCORING_LABELS,
                f"Missing label for dimension: {dimension}")

    def test_supported_formats_not_empty(self):
        """Verify supported format lists are non-empty."""
        self.assertTrue(len(SUPPORTED_RESUME_FORMATS) > 0, "Resume formats list is empty")
        self.assertTrue(len(SUPPORTED_JD_FORMATS) > 0, "JD formats list is empty")

    def test_supported_formats_include_common_types(self):
        """Verify common file formats are supported."""
        self.assertIn(".pdf", SUPPORTED_RESUME_FORMATS)
        self.assertIn(".txt", SUPPORTED_RESUME_FORMATS)
        self.assertIn(".docx", SUPPORTED_RESUME_FORMATS)

    def test_validation_constants_positive(self):
        """Verify validation constants are positive numbers."""
        for key, value in VALIDATION.items():
            self.assertGreater(value, 0, f"Validation['{key}'] should be positive")

    def test_prompts_exist(self):
        """Verify all required prompt templates are defined."""
        required_prompts = ["resume_extraction", "job_extraction", "matching", "comparative_ranking"]
        for prompt_name in required_prompts:
            self.assertIn(prompt_name, PROMPTS, f"Missing prompt: {prompt_name}")
            self.assertTrue(len(PROMPTS[prompt_name]) > 50,
                f"Prompt '{prompt_name}' seems too short")

    def test_different_providers(self):
        """Verify the two LLMs are from different providers."""
        # Gemini is from Google, Llama is from Meta/Groq
        gemini_name = LLM_CONFIG["gemini_flash"]["model_name"]
        llama_name = LLM_CONFIG["groq_llama"]["model_name"]
        self.assertNotEqual(gemini_name, llama_name,
            "Both LLMs should be different models from different providers")
        self.assertIn("gemini", gemini_name.lower(), "LLM 1 should be Gemini")
        self.assertIn("llama", llama_name.lower(), "LLM 2 should be Llama")


# ============================================================================
# TEST CLASS 2: Utility Functions Tests
# ============================================================================
class TestUtils(unittest.TestCase):
    """
    Test suite for utility functions (utils.py).

    Tests text cleaning, JSON parsing, score formatting, and validation
    functions that operate without LLM API calls.

    Example:
        >>> python -m pytest test_pipeline.py::TestUtils -v
    """

    def test_clean_text_removes_extra_whitespace(self):
        """Verify clean_text normalizes multiple spaces to single space."""
        result = clean_text("Hello    World")
        self.assertEqual(result, "Hello World")

    def test_clean_text_normalizes_line_endings(self):
        """Verify clean_text converts Windows line endings to Unix."""
        result = clean_text("Line1\r\nLine2\r\nLine3")
        self.assertNotIn("\r", result)

    def test_clean_text_collapses_blank_lines(self):
        """Verify clean_text collapses 3+ newlines to 2."""
        result = clean_text("Para1\n\n\n\n\nPara2")
        self.assertEqual(result, "Para1\n\nPara2")

    def test_clean_text_strips_whitespace(self):
        """Verify clean_text strips leading and trailing whitespace."""
        result = clean_text("   Hello World   ")
        self.assertEqual(result, "Hello World")

    def test_clean_text_empty_string(self):
        """Verify clean_text handles empty strings."""
        result = clean_text("")
        self.assertEqual(result, "")

    def test_safe_json_parse_valid_json(self):
        """Verify safe_json_parse handles valid JSON strings."""
        result = safe_json_parse('{"name": "John", "age": 30}')
        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "John")
        self.assertEqual(result["age"], 30)

    def test_safe_json_parse_markdown_wrapped(self):
        """Verify safe_json_parse extracts JSON from markdown code blocks."""
        markdown = '```json\n{"name": "John"}\n```'
        result = safe_json_parse(markdown)
        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "John")

    def test_safe_json_parse_with_extra_text(self):
        """Verify safe_json_parse extracts JSON from surrounding text."""
        text = 'Here is the result: {"name": "John"} Hope this helps!'
        result = safe_json_parse(text)
        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "John")

    def test_safe_json_parse_invalid_json(self):
        """Verify safe_json_parse returns None for non-JSON text."""
        result = safe_json_parse("This is not JSON at all")
        self.assertIsNone(result)

    def test_safe_json_parse_array(self):
        """Verify safe_json_parse handles JSON arrays."""
        result = safe_json_parse('[1, 2, 3]')
        self.assertIsNotNone(result)
        self.assertEqual(result, [1, 2, 3])

    def test_validate_resume_text_valid(self):
        """Verify valid resume text passes validation."""
        # Create text longer than min threshold
        text = "John Doe Software Engineer " * 10
        is_valid, msg = validate_resume_text(text)
        self.assertTrue(is_valid)

    def test_validate_resume_text_none(self):
        """Verify None resume text fails validation."""
        is_valid, msg = validate_resume_text(None)
        self.assertFalse(is_valid)

    def test_validate_resume_text_empty(self):
        """Verify empty resume text fails validation."""
        is_valid, msg = validate_resume_text("")
        self.assertFalse(is_valid)

    def test_validate_resume_text_too_short(self):
        """Verify very short resume text fails validation."""
        is_valid, msg = validate_resume_text("abc")
        self.assertFalse(is_valid)

    def test_format_score_display(self):
        """Verify format_score creates proper display string."""
        result = format_score(7.5, 10.0)
        self.assertIn("7.50", result)
        self.assertIn("10.00", result)
        self.assertIn("75.0%", result)

    def test_format_score_zero(self):
        """Verify format_score handles zero scores."""
        result = format_score(0, 10.0)
        self.assertIn("0.00", result)
        self.assertIn("0.0%", result)

    def test_format_score_perfect(self):
        """Verify format_score handles perfect scores."""
        result = format_score(10.0, 10.0)
        self.assertIn("100.0%", result)

    def test_format_time_elapsed_milliseconds(self):
        """Verify format_time_elapsed shows ms for sub-second times."""
        result = format_time_elapsed(0.45)
        self.assertIn("ms", result)

    def test_format_time_elapsed_seconds(self):
        """Verify format_time_elapsed shows seconds for <60s."""
        result = format_time_elapsed(23.5)
        self.assertIn("s", result)
        self.assertNotIn("m", result)

    def test_format_time_elapsed_minutes(self):
        """Verify format_time_elapsed shows minutes for >=60s."""
        result = format_time_elapsed(125.7)
        self.assertIn("m", result)

    def test_truncate_text_short(self):
        """Verify truncate_text returns short text unchanged."""
        result = truncate_text("Hello World", 20)
        self.assertEqual(result, "Hello World")

    def test_truncate_text_long(self):
        """Verify truncate_text truncates long text with suffix."""
        result = truncate_text("Hello World", 8)
        self.assertTrue(len(result) <= 8)
        self.assertTrue(result.endswith("..."))


# ============================================================================
# TEST CLASS 3: Similarity Scorer Tests
# ============================================================================
class TestSimilarityScorer(unittest.TestCase):
    """
    Test suite for the TF-IDF similarity scorer (similarity_scorer.py).

    Tests the embedding-based baseline similarity computation between
    candidate resumes and job descriptions.

    Example:
        >>> python -m pytest test_pipeline.py::TestSimilarityScorer -v
    """

    def setUp(self):
        """Set up test fixtures with sample resume and job data."""
        # Initialize the scorer
        self.scorer = SimilarityScorer()

        # Sample resume data (strong match)
        self.resume_strong = {
            "name": "Alice Kumar",
            "skills": ["Python", "Machine Learning", "TensorFlow", "PyTorch",
                        "Natural Language Processing", "Deep Learning"],
            "summary": "Senior ML Engineer with 6 years of experience in machine learning",
            "experience": [
                {
                    "title": "Senior Machine Learning Engineer",
                    "responsibilities": [
                        "Built NLP pipelines using Python and TensorFlow",
                        "Deployed ML models on AWS SageMaker",
                    ]
                }
            ],
            "education": [{"degree": "M.Tech", "field": "Computer Science"}],
            "certifications": ["AWS Certified ML Specialty"],
        }

        # Sample resume data (weak match)
        self.resume_weak = {
            "name": "Bob Wilson",
            "skills": ["JavaScript", "React", "HTML", "CSS", "Node.js"],
            "summary": "Frontend developer with 3 years of web development",
            "experience": [
                {
                    "title": "Frontend Developer",
                    "responsibilities": [
                        "Built responsive web applications using React",
                        "Implemented UI components with CSS and HTML",
                    ]
                }
            ],
            "education": [{"degree": "B.Sc", "field": "Information Technology"}],
            "certifications": [],
        }

        # Sample job description (ML Engineer)
        self.job_data = {
            "job_title": "Senior Machine Learning Engineer",
            "required_skills": ["Python", "Machine Learning", "TensorFlow",
                                 "Deep Learning", "NLP"],
            "preferred_skills": ["PyTorch", "AWS", "Docker"],
            "responsibilities": [
                "Design and implement ML pipelines",
                "Deploy models to production on cloud platforms",
            ],
            "domain_keywords": ["machine learning", "artificial intelligence"],
            "soft_skills_required": ["communication", "teamwork"],
            "required_education": {
                "minimum_degree": "Master's",
                "preferred_fields": ["Computer Science", "Machine Learning"]
            }
        }

    def test_strong_match_higher_than_weak(self):
        """Verify strong-match resume scores higher than weak-match resume."""
        strong_result = self.scorer.compute_similarity(self.resume_strong, self.job_data)
        weak_result = self.scorer.compute_similarity(self.resume_weak, self.job_data)

        self.assertGreater(
            strong_result["overall_similarity"],
            weak_result["overall_similarity"],
            "Strong match should have higher similarity than weak match"
        )

    def test_skills_similarity_strong(self):
        """Verify skills similarity is high for matching skill sets."""
        result = self.scorer.compute_similarity(self.resume_strong, self.job_data)
        self.assertGreater(result["skills_similarity"], 0.3,
            "Skills similarity for strong match should be above 0.3")

    def test_skills_similarity_weak(self):
        """Verify skills similarity is low for non-matching skill sets."""
        result = self.scorer.compute_similarity(self.resume_weak, self.job_data)
        self.assertLess(result["skills_similarity"], 0.5,
            "Skills similarity for weak match should be below 0.5")

    def test_similarity_range(self):
        """Verify similarity scores are in valid range [0, 1]."""
        result = self.scorer.compute_similarity(self.resume_strong, self.job_data)
        self.assertGreaterEqual(result["overall_similarity"], 0.0)
        self.assertLessEqual(result["overall_similarity"], 1.0)
        self.assertGreaterEqual(result["skills_similarity"], 0.0)
        self.assertLessEqual(result["skills_similarity"], 1.0)

    def test_top_matching_terms_not_empty(self):
        """Verify top matching terms are found for matching resume."""
        result = self.scorer.compute_similarity(self.resume_strong, self.job_data)
        self.assertTrue(len(result["top_matching_terms"]) > 0,
            "Should find at least some matching terms")

    def test_similarity_percentage(self):
        """Verify similarity_percentage is overall_similarity * 100."""
        result = self.scorer.compute_similarity(self.resume_strong, self.job_data)
        expected_pct = round(result["overall_similarity"] * 100, 1)
        self.assertAlmostEqual(result["similarity_percentage"], expected_pct, places=0)

    def test_batch_similarity(self):
        """Verify batch computation returns results for all candidates."""
        resumes = [self.resume_strong, self.resume_weak]
        results = self.scorer.compute_batch_similarity(resumes, self.job_data)
        self.assertEqual(len(results), 2, "Should return results for both candidates")

    def test_batch_sorted_by_similarity(self):
        """Verify batch results are sorted by similarity (descending)."""
        resumes = [self.resume_weak, self.resume_strong]  # Weak first
        results = self.scorer.compute_batch_similarity(resumes, self.job_data)
        # First result should have higher similarity (sorted descending)
        self.assertGreaterEqual(
            results[0]["overall_similarity"],
            results[1]["overall_similarity"],
            "Batch results should be sorted by similarity descending"
        )

    def test_empty_resume(self):
        """Verify scorer handles empty resume gracefully."""
        empty_resume = {"name": "Empty", "skills": [], "experience": []}
        result = self.scorer.compute_similarity(empty_resume, self.job_data)
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result["overall_similarity"], 0.0)

    def test_identical_texts(self):
        """Verify self-similarity is high (close to 1.0)."""
        # Use the same data as both resume and job
        identical_data = {
            "name": "Test",
            "skills": ["Python", "Machine Learning"],
            "summary": "Python Machine Learning",
            "experience": [],
            "required_skills": ["Python", "Machine Learning"],
            "preferred_skills": [],
            "responsibilities": [],
            "domain_keywords": [],
            "soft_skills_required": [],
            "required_education": {},
        }
        result = self.scorer.compute_similarity(identical_data, identical_data)
        # Self-similarity should be high (may not be exactly 1.0 due to extraction method)
        self.assertGreater(result["skills_similarity"], 0.5,
            "Self-similarity should be high")


# ============================================================================
# TEST CLASS 4: Scoring Weight Tests
# ============================================================================
class TestScoringWeights(unittest.TestCase):
    """
    Test suite for scoring weight calculations.

    Verifies that weighted score computation works correctly with
    different score distributions across the 6 dimensions.

    Example:
        >>> python -m pytest test_pipeline.py::TestScoringWeights -v
    """

    def test_perfect_scores(self):
        """Verify perfect 10/10 scores produce 100% weighted score."""
        scores = {dim: 10 for dim in SCORING_WEIGHTS}
        weighted = sum(scores[dim] * weight for dim, weight in SCORING_WEIGHTS.items())
        weighted_pct = (weighted / 10) * 100
        self.assertAlmostEqual(weighted_pct, 100.0, places=1)

    def test_zero_scores(self):
        """Verify all-zero scores produce 0% weighted score."""
        scores = {dim: 0 for dim in SCORING_WEIGHTS}
        weighted = sum(scores[dim] * weight for dim, weight in SCORING_WEIGHTS.items())
        weighted_pct = (weighted / 10) * 100
        self.assertAlmostEqual(weighted_pct, 0.0, places=1)

    def test_mixed_scores(self):
        """Verify weighted score is between min and max dimension scores."""
        scores = {"skills": 8, "experience": 6, "education": 7,
                  "domain_knowledge": 5, "certifications": 3, "soft_skills": 7}
        weighted = sum(scores[dim] * weight for dim, weight in SCORING_WEIGHTS.items())
        weighted_pct = (weighted / 10) * 100
        # Weighted percentage should be between min (30%) and max (80%)
        self.assertGreater(weighted_pct, 30)
        self.assertLess(weighted_pct, 80)

    def test_skills_has_highest_weight(self):
        """Verify skills dimension has the highest weight (most important)."""
        max_dim = max(SCORING_WEIGHTS, key=SCORING_WEIGHTS.get)
        self.assertEqual(max_dim, "skills",
            "Skills should have the highest weight")

    def test_experience_has_second_highest_weight(self):
        """Verify experience is the second most important dimension."""
        sorted_dims = sorted(SCORING_WEIGHTS.items(), key=lambda x: x[1], reverse=True)
        self.assertEqual(sorted_dims[1][0], "experience",
            "Experience should have the second highest weight")


# ============================================================================
# MAIN: Run tests when executed directly
# ============================================================================
if __name__ == "__main__":
    """
    Run all unit tests and display results.

    Usage:
        python test_pipeline.py              # Run all tests
        python test_pipeline.py -v           # Verbose output
        python -m pytest test_pipeline.py -v # Using pytest
    """
    # Create a test suite with all test classes
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestUtils))
    suite.addTests(loader.loadTestsFromTestCase(TestSimilarityScorer))
    suite.addTests(loader.loadTestsFromTestCase(TestScoringWeights))

    # Run with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Exit with appropriate code (0 = all passed, 1 = failures)
    sys.exit(0 if result.wasSuccessful() else 1)
