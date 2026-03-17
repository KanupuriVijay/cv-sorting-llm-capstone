"""
job_parser.py - Job Description Parsing Module for CV Sorting using LLMs
=========================================================================
This module handles parsing job descriptions into structured requirements:
    1. File reading: Extract raw text from job description files (PDF/DOCX/TXT)
    2. Text cleaning: Normalize whitespace and remove formatting artifacts
    3. LLM extraction: Use Google Gemini 2.5 Flash to extract structured requirements (JSON)
    4. Validation: Ensure extracted requirements are complete and well-formed

The parser converts free-text job descriptions into a standardized JSON format
containing required skills, experience levels, education requirements, and more.

Pipeline Flow:
    job_description.txt -> read_file_text() -> clean_text() -> LLM extraction -> JSON

Example Output JSON:
    {
        "job_title": "Senior Software Engineer",
        "required_skills": ["Python", "AWS", "Docker"],
        "min_experience_years": 5,
        "required_education": {"minimum_degree": "Bachelor's", "preferred_fields": ["CS"]},
        ...
    }

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# IMPORTS
# ============================================================================

import os         # Operating system interface for file path operations
import json       # JSON encoding/decoding for structured job data
import time       # Time utilities for measuring parsing duration
from typing import Optional, Dict, List, Any  # Type hints for function signatures

# Import configuration: prompt templates, supported formats, validation limits
from config import PROMPTS, SUPPORTED_JD_FORMATS, VALIDATION

# Import utility functions: file reading, text cleaning, logging, validation
from utils import (
    setup_logger,           # Create a named logger for this module
    read_file_text,         # Extract text from PDF/DOCX/TXT files
    clean_text,             # Normalize whitespace and remove artifacts
    validate_file,          # Validate file existence, format, and size
    safe_json_parse,        # Parse JSON with fallback strategies
    truncate_text,          # Truncate long text for logging
)

# Import the LLM engine base class for type hints
from llm_engine import LLMEngine  # Abstract base class for LLM engines

# Create a module-level logger for job description parsing operations
# Example: logger.info("Parsing JD: swe_role.txt") -> logs to console
logger = setup_logger("job_parser")


# ============================================================================
# CLASS: JobParser
# ============================================================================
class JobParser:
    """
    Parses job descriptions from files or text into structured requirements.

    This class supports two input modes:
    1. File mode: Parse from a file path (PDF/DOCX/TXT)
    2. Text mode: Parse from raw text string (e.g., pasted from job board)

    The parsing pipeline:
    validate -> extract text (if file) -> clean -> LLM extraction -> validate

    Attributes:
        llm_engine (LLMEngine): The LLM engine for extraction (typically Groq).
        parsed_job (Dict): The most recently parsed job description data.

    Example:
        >>> from llm_engine import create_engine
        >>> groq = create_engine("groq", api_key="gsk_xxx")
        >>> parser = JobParser(llm_engine=groq)
        >>> # Mode 1: Parse from file
        >>> job_data = parser.parse_from_file("./job_descriptions/swe_senior.txt")
        >>> # Mode 2: Parse from text
        >>> job_data = parser.parse_from_text("We need a Python developer with 5+ years...")
        >>> print(job_data["job_title"])  # "Senior Python Developer"
        >>> print(job_data["required_skills"])  # ["Python", "Django", "PostgreSQL"]
    """

    def __init__(self, llm_engine: LLMEngine):
        """
        Initialize the JobParser with an LLM engine for extraction.

        Args:
            llm_engine (LLMEngine): An initialized LLM engine instance.
                                     Should be GeminiFlashEngine (Gemini 2.5 Flash) for best results.
                                     Example: create_engine("groq", api_key="gsk_xxx")

        Example:
            >>> groq = create_engine("groq", api_key="gsk_xxx")
            >>> parser = JobParser(llm_engine=groq)
        """
        # Store the LLM engine instance for structured extraction
        self.llm_engine = llm_engine

        # Store the most recently parsed job description (None until first parse)
        self.parsed_job = None

        # Log initialization
        logger.info(f"JobParser initialized with {llm_engine.__class__.__name__}")

    def parse_from_file(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Parse a job description from a file into structured requirements.

        Reads the file, extracts text, cleans it, and sends it to the LLM
        for structured extraction. Supports PDF, DOCX, and TXT formats.

        Args:
            file_path (str): Path to the job description file.
                             Example: "./job_descriptions/senior_swe.pdf"

        Returns:
            Optional[Dict[str, Any]]: Parsed job description as a dictionary, or
                                       None if parsing fails.

        Example:
            >>> job = parser.parse_from_file("./jd/software_engineer.txt")
            >>> print(job["job_title"])  # "Senior Software Engineer"
            >>> print(job["required_skills"])  # ["Python", "Java", "SQL", "AWS"]
            >>> print(job["min_experience_years"])  # 5
        """
        # Get the filename for logging
        filename = os.path.basename(file_path)

        # Log the start of parsing
        logger.info(f"Parsing job description from file: {filename}")

        # ---- STEP 1: Validate the file ----
        # Check existence, format, and size
        is_valid, message = validate_file(
            file_path=file_path,
            supported_formats=SUPPORTED_JD_FORMATS,  # [".pdf", ".docx", ".txt"]
            max_size_mb=VALIDATION["max_resume_size_mb"]  # Use same size limit
        )

        # If validation fails, return None
        if not is_valid:
            logger.error(f"JD file validation failed: {message}")
            return None

        # ---- STEP 2: Extract text from file ----
        raw_text = read_file_text(file_path)

        # Check if text extraction was successful
        if not raw_text or len(raw_text.strip()) < VALIDATION["min_jd_text_chars"]:
            logger.error(f"JD text extraction failed or text too short for: {filename}")
            return None

        # ---- STEP 3: Clean the text and parse ----
        cleaned_text = clean_text(raw_text)

        # Use the common parsing method
        return self._parse_text(cleaned_text, source=filename)

    def parse_from_text(self, job_text: str) -> Optional[Dict[str, Any]]:
        """
        Parse a job description from raw text string.

        Useful when the job description is provided as text (e.g., pasted
        from a job board, command line argument, or API response).

        Args:
            job_text (str): Raw job description text.
                            Example: "We are looking for a Senior Data Scientist
                                      with 5+ years of experience in ML..."

        Returns:
            Optional[Dict[str, Any]]: Parsed job description as a dictionary.

        Example:
            >>> jd_text = '''
            ... Senior Software Engineer
            ... Requirements: 5+ years Python, AWS experience
            ... Skills: Python, Django, PostgreSQL, Docker
            ... Education: BS in Computer Science required
            ... '''
            >>> job = parser.parse_from_text(jd_text)
            >>> print(job["required_skills"])  # ["Python", "Django", "PostgreSQL", "Docker"]
        """
        # Log the parsing request
        logger.info(f"Parsing job description from text ({len(job_text)} chars)")

        # Validate text length
        if not job_text or len(job_text.strip()) < VALIDATION["min_jd_text_chars"]:
            logger.error("Job description text is empty or too short")
            return None

        # Validate maximum length
        if len(job_text.strip()) > VALIDATION["max_jd_text_chars"]:
            logger.warning(
                f"Job description text is very long ({len(job_text)} chars). "
                f"Truncating to {VALIDATION['max_jd_text_chars']} chars."
            )
            # Truncate to maximum allowed length
            job_text = job_text[:VALIDATION["max_jd_text_chars"]]

        # Clean the text
        cleaned_text = clean_text(job_text)

        # Use the common parsing method
        return self._parse_text(cleaned_text, source="direct_text_input")

    def _parse_text(
        self,
        cleaned_text: str,
        source: str = "unknown"
    ) -> Optional[Dict[str, Any]]:
        """
        Internal method: Parse cleaned text into structured job requirements using LLM.

        This is the core parsing logic shared by both parse_from_file() and
        parse_from_text(). It builds the prompt, calls the LLM, parses the
        response, and validates the result.

        Args:
            cleaned_text (str): Pre-cleaned job description text.
                                Example: "Senior SWE role at Google. Need Python, 5+ yrs..."
            source (str): Source identifier for logging/metadata.
                          Example: "senior_swe.txt" or "direct_text_input"

        Returns:
            Optional[Dict[str, Any]]: Parsed job description dictionary.

        Example:
            >>> result = parser._parse_text("Python developer needed, 3+ years", "jd.txt")
            >>> print(result["required_skills"])  # ["Python"]
            >>> print(result["min_experience_years"])  # 3
        """
        # Record start time
        start_time = time.time()

        # ---- Build the LLM prompt ----
        # Insert the cleaned text into the job extraction prompt template
        # PROMPTS["job_extraction"] is defined in config.py with {job_text} placeholder
        extraction_prompt = PROMPTS["job_extraction"].format(
            job_text=cleaned_text  # Fill in the job description text placeholder
        )

        # ---- Call the LLM ----
        logger.info(f"Sending job description to LLM for extraction (source: {source})")
        llm_response = self.llm_engine.generate(extraction_prompt)

        # Check if LLM call was successful
        if llm_response is None:
            logger.error("LLM extraction failed: No response received")
            return None

        # ---- Parse JSON response ----
        # Use safe_json_parse which handles markdown blocks and other formats
        parsed_data = safe_json_parse(llm_response)

        # Check if JSON parsing succeeded
        if parsed_data is None:
            logger.error(f"JSON parsing failed for job description from {source}")
            logger.debug(f"Raw LLM response: {truncate_text(llm_response, 500)}")
            return None

        # ---- Validate and enrich ----
        validated_data = self._validate_and_enrich(parsed_data, source)

        # Calculate elapsed time
        elapsed = time.time() - start_time

        # Store the parsed job for later access
        self.parsed_job = validated_data

        # Log successful parsing
        logger.info(f"Job description parsed successfully in {elapsed:.2f}s")
        logger.info(f"  - Title: {validated_data.get('job_title', 'Unknown')}")
        logger.info(f"  - Required Skills: {len(validated_data.get('required_skills', []))}")
        logger.info(f"  - Min Experience: {validated_data.get('min_experience_years', 'N/A')} years")

        # Return the parsed and validated job description
        return validated_data

    def _validate_and_enrich(
        self,
        parsed_data: Dict[str, Any],
        source: str
    ) -> Dict[str, Any]:
        """
        Validate extracted job data fields and add metadata.

        Ensures all expected fields are present with correct types, applies
        default values for missing fields, and adds source metadata.

        Args:
            parsed_data (Dict): Raw parsed data from LLM extraction.
                                Example: {"job_title": "SWE", "required_skills": ["Python"]}
            source (str): Source identifier for metadata.
                          Example: "senior_swe.txt"

        Returns:
            Dict[str, Any]: Validated and enriched job description data.

        Example:
            >>> raw = {"job_title": "SWE"}  # Incomplete data
            >>> enriched = parser._validate_and_enrich(raw, "jd.txt")
            >>> print(enriched["required_skills"])  # [] (default empty list)
            >>> print(enriched["min_experience_years"])  # 0 (default)
        """
        # Define expected fields with their default values
        # Same pattern as resume_parser: ensures all fields exist
        defaults = {
            "job_title": "",                  # Job title (string)
            "company": None,                  # Company name (string or null)
            "department": None,               # Department (string or null)
            "location": None,                 # Job location (string or null)
            "job_type": None,                 # Full-time/Part-time (string or null)
            "summary": "",                    # Brief job summary (string)
            "required_skills": [],            # Must-have skills (list)
            "preferred_skills": [],           # Nice-to-have skills (list)
            "min_experience_years": 0,        # Minimum years required (number)
            "max_experience_years": None,     # Maximum years (number or null)
            "required_education": {},         # Education requirements (dict)
            "responsibilities": [],           # Job responsibilities (list)
            "required_certifications": [],    # Required certs (list)
            "preferred_certifications": [],   # Preferred certs (list)
            "domain_keywords": [],            # Domain/industry keywords (list)
            "soft_skills_required": [],       # Required soft skills (list)
        }

        # Build the validated data dictionary
        validated = {}

        # Iterate through expected fields and apply defaults where needed
        for field_name, default_value in defaults.items():
            # Get value from parsed data, fall back to default
            value = parsed_data.get(field_name, default_value)

            # Type validation for list fields
            if isinstance(default_value, list) and not isinstance(value, list):
                # Convert single string to list, or use default for other types
                if value and isinstance(value, str):
                    value = [value]
                else:
                    value = default_value

            # Type validation for numeric fields
            elif isinstance(default_value, (int, float)) and default_value is not None:
                try:
                    value = float(value) if value is not None else default_value
                except (ValueError, TypeError):
                    value = default_value

            # Type validation for dict fields
            elif isinstance(default_value, dict) and not isinstance(value, dict):
                value = default_value

            # Store the validated value
            validated[field_name] = value

        # Add metadata
        validated["_metadata"] = {
            "source": source,                                  # Source identifier
            "parser_engine": self.llm_engine.__class__.__name__,  # e.g., "GroqEngine"
            "parser_model": self.llm_engine.model_name,          # e.g., "llama-3.3-70b-versatile"
        }

        # Return validated data
        return validated

    def get_parsed_job(self) -> Optional[Dict[str, Any]]:
        """
        Get the most recently parsed job description.

        Returns the cached result from the last successful parse operation.
        Returns None if no job has been parsed yet.

        Returns:
            Optional[Dict[str, Any]]: The last parsed job description, or None.

        Example:
            >>> parser.parse_from_file("./jd/swe.txt")
            >>> job = parser.get_parsed_job()
            >>> print(job["job_title"])  # "Software Engineer"
        """
        # Return the stored parsed job (set during parse operations)
        # Returns None if no parsing has been done yet
        return self.parsed_job
