"""
resume_parser.py - Resume Parsing Module for CV Sorting using LLMs
===================================================================
This module handles the end-to-end parsing of candidate resumes:
    1. File reading: Extract raw text from PDF/DOCX/TXT resume files
    2. Text cleaning: Normalize whitespace, remove artifacts
    3. LLM extraction: Use Google Gemini 2.5 Flash to extract structured data (JSON)
    4. Validation: Ensure extracted data meets quality standards

The parsing pipeline converts unstructured resume documents into a
standardized JSON format that can be compared against job requirements.

Pipeline Flow:
    resume.pdf -> read_file_text() -> clean_text() -> LLM extraction -> JSON

Example Output JSON:
    {
        "name": "John Doe",
        "skills": ["Python", "Machine Learning", "SQL"],
        "experience": [{"company": "Google", "title": "SWE", "years": 3}],
        "education": [{"degree": "B.Tech", "field": "CS", "institution": "IIT"}],
        ...
    }

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# IMPORTS
# ============================================================================

import os         # Operating system interface for file path operations
import json       # JSON encoding/decoding for structured resume data
import time       # Time utilities for measuring parsing duration
from typing import Optional, Dict, List, Any, Tuple  # Type hints for function signatures

# Import configuration: prompt templates, supported formats, validation limits
from config import PROMPTS, SUPPORTED_RESUME_FORMATS, VALIDATION

# Import utility functions: file reading, text cleaning, logging, validation
from utils import (
    setup_logger,           # Create a named logger for this module
    read_file_text,         # Extract text from PDF/DOCX/TXT files
    clean_text,             # Normalize whitespace and remove artifacts
    validate_file,          # Validate file existence, format, and size
    validate_resume_text,   # Validate extracted text quality
    safe_json_parse,        # Parse JSON with fallback strategies
    truncate_text,          # Truncate long text for logging
)

# Import the LLM engine for structured extraction
from llm_engine import LLMEngine  # Abstract base class for LLM engines

# Create a module-level logger for resume parsing operations
# Example: logger.info("Parsing resume: john_doe.pdf") -> logs to console
logger = setup_logger("resume_parser")


# ============================================================================
# CLASS: ResumeParser
# ============================================================================
class ResumeParser:
    """
    Parses candidate resumes from files into structured JSON data.

    This class orchestrates the full resume parsing pipeline:
    1. Validates the resume file (format, size, existence)
    2. Extracts raw text using format-specific readers
    3. Cleans and normalizes the text
    4. Sends text to LLM (Google Gemini 2.5 Flash) for structured extraction
    5. Validates and returns the extracted JSON data

    Attributes:
        llm_engine (LLMEngine): The LLM engine to use for extraction.
                                 Typically GeminiFlashEngine with Gemini 2.5 Flash.
        parsed_count (int): Counter of successfully parsed resumes.
        failed_count (int): Counter of failed resume parse attempts.

    Example:
        >>> from llm_engine import create_engine
        >>> groq = create_engine("groq", api_key="gsk_xxx")
        >>> parser = ResumeParser(llm_engine=groq)
        >>> result = parser.parse_resume("./resumes/john_doe.pdf")
        >>> print(result["name"])  # "John Doe"
        >>> print(result["skills"])  # ["Python", "Machine Learning", "SQL"]
    """

    def __init__(self, llm_engine: LLMEngine):
        """
        Initialize the ResumeParser with an LLM engine for extraction.

        Args:
            llm_engine (LLMEngine): An initialized LLM engine instance.
                                     Should be GeminiFlashEngine (Gemini 2.5 Flash) for best results.
                                     Example: create_engine("groq", api_key="gsk_xxx")

        Example:
            >>> groq = create_engine("groq", api_key="gsk_xxx")
            >>> parser = ResumeParser(llm_engine=groq)
            >>> print(parser.parsed_count)  # 0 (no resumes parsed yet)
        """
        # Store the LLM engine instance for use in extraction
        # This engine sends prompts to the LLM and receives structured responses
        self.llm_engine = llm_engine

        # Initialize counter for successfully parsed resumes
        # Incremented each time parse_resume() succeeds
        self.parsed_count = 0

        # Initialize counter for failed resume parse attempts
        # Incremented when parse_resume() encounters an error
        self.failed_count = 0

        # Log initialization
        logger.info(f"ResumeParser initialized with {llm_engine.__class__.__name__}")

    def parse_resume(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Parse a single resume file into structured JSON data.

        This is the main entry point for resume parsing. It runs the full
        pipeline: validate -> extract text -> clean -> LLM parse -> validate.

        Args:
            file_path (str): Path to the resume file (PDF, DOCX, or TXT).
                             Example: "./resumes/john_doe_resume.pdf"

        Returns:
            Optional[Dict[str, Any]]: Parsed resume as a dictionary with fields:
                - name (str): Candidate's full name
                - email (str): Email address
                - phone (str): Phone number
                - skills (list): Technical/hard skills
                - experience (list): Work experience entries
                - education (list): Education entries
                - certifications (list): Certifications
                - projects (list): Notable projects
                - and more...
                Returns None if parsing fails at any stage.

        Example:
            >>> result = parser.parse_resume("./resumes/alice_smith.pdf")
            >>> if result:
            ...     print(f"Name: {result['name']}")
            ...     print(f"Skills: {', '.join(result['skills'])}")
            ...     print(f"Experience: {result['total_experience_years']} years")
            # Output:
            # Name: Alice Smith
            # Skills: Python, TensorFlow, SQL, Docker
            # Experience: 5 years
        """
        # Record start time for performance measurement
        start_time = time.time()

        # Get just the filename for logging (without full directory path)
        # Example: "/path/to/resumes/john.pdf" -> "john.pdf"
        filename = os.path.basename(file_path)

        # Log the start of parsing for this resume
        logger.info(f"Starting resume parsing: {filename}")

        # ---- STEP 1: Validate the file ----
        # Check that the file exists, has a supported format, and is within size limits
        is_valid, message = validate_file(
            file_path=file_path,
            supported_formats=SUPPORTED_RESUME_FORMATS,  # [".pdf", ".docx", ".doc", ".txt"]
            max_size_mb=VALIDATION["max_resume_size_mb"]  # 10 MB limit
        )

        # If file validation fails, log the reason and return None
        if not is_valid:
            logger.error(f"File validation failed for {filename}: {message}")
            self.failed_count += 1  # Increment failure counter
            return None

        # ---- STEP 2: Extract raw text from the file ----
        # Uses format-specific readers (PyPDF2 for PDF, python-docx for DOCX)
        logger.info(f"Extracting text from {filename}...")
        raw_text = read_file_text(file_path)

        # Validate the extracted text (check for empty/corrupted extraction)
        is_valid, message = validate_resume_text(raw_text)

        # If text validation fails, log and return None
        if not is_valid:
            logger.error(f"Text validation failed for {filename}: {message}")
            self.failed_count += 1  # Increment failure counter
            return None

        # ---- STEP 3: Clean and normalize the text ----
        # Removes extra whitespace, control characters, normalizes line endings
        cleaned_text = clean_text(raw_text)

        # Log the text extraction results
        logger.info(f"Extracted {len(cleaned_text)} characters from {filename}")
        logger.debug(f"Preview: {truncate_text(cleaned_text, 200)}")

        # ---- STEP 4: Send to LLM for structured extraction ----
        # Build the prompt by inserting the cleaned text into the template
        # PROMPTS["resume_extraction"] is the template from config.py
        extraction_prompt = PROMPTS["resume_extraction"].format(
            resume_text=cleaned_text  # Insert the resume text into the prompt template
        )

        # Call the LLM to extract structured data from the resume text
        logger.info(f"Sending {filename} to LLM for structured extraction...")
        llm_response = self.llm_engine.generate(extraction_prompt)

        # Check if the LLM call was successful
        if llm_response is None:
            logger.error(f"LLM extraction failed for {filename}: No response received")
            self.failed_count += 1  # Increment failure counter
            return None

        # ---- STEP 5: Parse the LLM's JSON response ----
        # Use safe_json_parse which handles markdown code blocks and other formats
        parsed_data = safe_json_parse(llm_response)

        # Check if JSON parsing was successful
        if parsed_data is None:
            logger.error(f"JSON parsing failed for {filename}. LLM response was not valid JSON.")
            logger.debug(f"Raw LLM response: {truncate_text(llm_response, 500)}")
            self.failed_count += 1  # Increment failure counter
            return None

        # ---- STEP 6: Validate and enrich the parsed data ----
        # Add metadata about the source file and parsing process
        validated_data = self._validate_and_enrich(parsed_data, file_path, filename)

        # Calculate total parsing time
        elapsed = time.time() - start_time

        # Increment success counter
        self.parsed_count += 1

        # Log successful parsing with timing
        logger.info(f"Successfully parsed {filename} in {elapsed:.2f}s")
        logger.info(f"  - Name: {validated_data.get('name', 'Unknown')}")
        logger.info(f"  - Skills: {len(validated_data.get('skills', []))} found")
        logger.info(f"  - Experience: {validated_data.get('total_experience_years', 0)} years")

        # Return the structured resume data
        return validated_data

    def _validate_and_enrich(
        self,
        parsed_data: Dict[str, Any],
        file_path: str,
        filename: str
    ) -> Dict[str, Any]:
        """
        Validate extracted data fields and add metadata.

        Ensures all expected fields are present with correct types, adds
        default values for missing fields, and attaches source file metadata.

        Args:
            parsed_data (Dict): Raw parsed data from LLM extraction.
                                Example: {"name": "John", "skills": ["Python"]}
            file_path (str): Full path to the source file.
                             Example: "./resumes/john_doe.pdf"
            filename (str): Just the filename portion.
                            Example: "john_doe.pdf"

        Returns:
            Dict[str, Any]: Validated and enriched resume data with all fields guaranteed.

        Example:
            >>> raw = {"name": "John"}  # Missing many fields
            >>> enriched = parser._validate_and_enrich(raw, "./john.pdf", "john.pdf")
            >>> print(enriched["skills"])   # [] (default empty list)
            >>> print(enriched["source_file"])  # "john.pdf" (added metadata)
        """
        # Define the expected structure with default values for each field
        # This ensures every field exists even if the LLM didn't extract it
        # Type: str -> default "", list -> default [], int/float -> default 0
        defaults = {
            "name": "",                      # Candidate's full name (string)
            "email": None,                   # Email address (string or null)
            "phone": None,                   # Phone number (string or null)
            "location": None,                # Location/city (string or null)
            "summary": "",                   # Professional summary (string)
            "total_experience_years": 0,     # Total years of experience (number)
            "skills": [],                    # List of technical skills
            "experience": [],                # List of work experience entries
            "education": [],                 # List of education entries
            "certifications": [],            # List of certifications
            "projects": [],                  # List of projects
            "languages": [],                 # List of spoken languages
            "soft_skills": [],               # List of soft skills
        }

        # Start with the defaults and update with actual parsed data
        # This ensures all keys exist; parsed values override defaults
        validated = {}

        # Iterate through each expected field and apply validation
        for field_name, default_value in defaults.items():
            # Get the value from parsed data, or use default if missing
            # .get() returns the default if the key doesn't exist
            value = parsed_data.get(field_name, default_value)

            # Type validation: ensure lists are lists, strings are strings, etc.
            if isinstance(default_value, list) and not isinstance(value, list):
                # If we expected a list but got something else, wrap it or use default
                # Example: skills="Python" -> skills=["Python"]
                if value:
                    value = [value] if isinstance(value, str) else default_value
                else:
                    value = default_value

            elif isinstance(default_value, str) and value is None:
                # If we expected a string but got None, use empty string
                value = default_value

            elif isinstance(default_value, (int, float)):
                # If we expected a number, try to convert or use default
                try:
                    value = float(value) if value is not None else default_value
                except (ValueError, TypeError):
                    # Conversion failed - use default
                    value = default_value

            # Store the validated value
            validated[field_name] = value

        # Add metadata about the parsing source and process
        # This helps track which file each parsed result came from
        validated["_metadata"] = {
            "source_file": filename,               # Original filename
            "source_path": file_path,              # Full file path
            "parser_engine": self.llm_engine.__class__.__name__,  # e.g., "GroqEngine"
            "parser_model": self.llm_engine.model_name,  # e.g., "llama-3.3-70b-versatile"
        }

        # Return the validated and enriched data
        return validated

    def parse_multiple_resumes(
        self,
        file_paths: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Parse multiple resume files and return a list of structured results.

        Iterates through a list of resume file paths, parses each one, and
        collects successful results. Failed parses are logged but skipped.

        Args:
            file_paths (List[str]): List of paths to resume files.
                                    Example: ["./resumes/a.pdf", "./resumes/b.docx"]

        Returns:
            List[Dict[str, Any]]: List of successfully parsed resume dictionaries.
                                   Length may be less than input if some parsing failed.

        Example:
            >>> files = ["./resumes/alice.pdf", "./resumes/bob.docx", "./resumes/charlie.txt"]
            >>> results = parser.parse_multiple_resumes(files)
            >>> print(f"Successfully parsed {len(results)} of {len(files)} resumes")
            # "Successfully parsed 3 of 3 resumes"
            >>> for r in results:
            ...     print(f"  {r['name']}: {len(r['skills'])} skills")
            # "  Alice Smith: 8 skills"
            # "  Bob Johnson: 5 skills"
            # "  Charlie Brown: 12 skills"
        """
        # Initialize an empty list to collect successful parse results
        parsed_resumes = []

        # Get total count for progress tracking
        total_count = len(file_paths)

        # Log the start of batch parsing
        logger.info(f"Starting batch resume parsing: {total_count} files")

        # Iterate through each file path with index for progress display
        for index, file_path in enumerate(file_paths, start=1):
            # Print progress indicator to the terminal
            # Example: "[2/5] Parsing: bob_resume.docx"
            filename = os.path.basename(file_path)
            print(f"\n  [{index}/{total_count}] Parsing: {filename}")

            # Parse the individual resume using the full pipeline
            result = self.parse_resume(file_path)

            # Check if parsing was successful (result is not None)
            if result is not None:
                # Add the successfully parsed resume to our results list
                parsed_resumes.append(result)

                # Print success indicator
                print(f"  [{index}/{total_count}] ✓ Successfully parsed: "
                      f"{result.get('name', 'Unknown')}")
            else:
                # Parsing failed - log but continue with remaining files
                print(f"  [{index}/{total_count}] ✗ Failed to parse: {filename}")

        # Log batch parsing summary
        logger.info(
            f"Batch parsing complete: {len(parsed_resumes)}/{total_count} successful, "
            f"{total_count - len(parsed_resumes)} failed"
        )

        # Return the list of successfully parsed resumes
        return parsed_resumes

    def get_parsing_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the parsing operations performed.

        Returns a summary of how many resumes were parsed, how many failed,
        and the success rate. Also includes LLM engine usage statistics.

        Returns:
            Dict[str, Any]: Parsing statistics dictionary.

        Example:
            >>> stats = parser.get_parsing_stats()
            >>> print(stats)
            # {"parsed_count": 5, "failed_count": 1, "success_rate": "83.3%",
            #  "llm_stats": {"call_count": 5, "total_time_seconds": 15.2, ...}}
        """
        # Calculate total attempts and success rate
        total = self.parsed_count + self.failed_count  # Total parsing attempts
        success_rate = (self.parsed_count / total * 100) if total > 0 else 0  # Percentage

        # Return comprehensive statistics dictionary
        return {
            "parsed_count": self.parsed_count,      # Number of successful parses
            "failed_count": self.failed_count,      # Number of failed parses
            "total_attempted": total,                # Total attempts
            "success_rate": f"{success_rate:.1f}%",  # Success percentage
            "llm_stats": self.llm_engine.get_stats(),  # LLM usage stats
        }
