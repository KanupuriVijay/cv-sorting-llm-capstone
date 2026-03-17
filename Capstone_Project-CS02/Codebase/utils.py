"""
utils.py - Utility Functions Module for CV Sorting using LLMs
==============================================================
This module provides helper functions used across the entire pipeline:
    - File I/O operations (reading resumes, writing results)
    - Logging setup and configuration
    - Input validation (file size, format, content)
    - Text cleaning and preprocessing
    - JSON parsing with error recovery
    - Progress display utilities for terminal output

Example Usage:
    >>> from utils import setup_logger, validate_file, read_file_text, clean_text
    >>> logger = setup_logger("my_module")  # Creates a named logger
    >>> is_valid = validate_file("resume.pdf")  # Returns True if file is valid
    >>> text = read_file_text("resume.pdf")  # Extracts text content from PDF
    >>> cleaned = clean_text(text)  # Removes extra whitespace, special chars

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# IMPORTS
# ============================================================================

import os        # Operating system interface for file/path operations
import sys       # System-specific parameters (e.g., exit codes, stdout)
import json      # JSON encoding/decoding for structured data exchange
import re        # Regular expressions for text pattern matching/cleaning
import logging   # Python's built-in logging framework for debug/info/error messages
import csv       # CSV file reading/writing for tabular data export
import time      # Time utilities for measuring execution duration
from typing import Optional, Dict, List, Any, Tuple  # Type hints for function signatures
from pathlib import Path  # Object-oriented filesystem path handling

# Import config module for validation constants and logging settings
# Example: config.VALIDATION["max_resume_size_mb"] -> 10 (max 10MB per resume)
from config import VALIDATION, LOG_CONFIG, SUPPORTED_RESUME_FORMATS, SUPPORTED_JD_FORMATS


# ============================================================================
# FUNCTION 1: setup_logger
# ============================================================================
def setup_logger(name: str) -> logging.Logger:
    """
    Create and configure a named logger instance for a specific module.

    This function sets up a logger with the configured log level, format, and
    optional file handler. Each module creates its own logger for targeted
    debugging (e.g., "resume_parser", "matcher", "ranker").

    Args:
        name (str): The name for this logger, typically the module name.
                     Example: "resume_parser", "llm_engine", "matcher"

    Returns:
        logging.Logger: Configured logger instance ready for use.

    Example:
        >>> logger = setup_logger("resume_parser")
        >>> logger.info("Starting resume parsing for candidate: John Doe")
        # Output: 2026-03-15 10:30:00 [INFO] resume_parser: Starting resume parsing...
        >>> logger.error("Failed to parse PDF: file corrupted")
        # Output: 2026-03-15 10:30:01 [ERROR] resume_parser: Failed to parse PDF...
    """
    # Create a new logger with the given module name
    # Example: logging.getLogger("resume_parser") -> Logger for resume_parser module
    logger = logging.getLogger(name)

    # Set the logging level from config (e.g., "INFO" -> only INFO, WARNING, ERROR shown)
    # DEBUG shows everything, INFO shows info+warnings+errors, ERROR shows only errors
    logger.setLevel(getattr(logging, LOG_CONFIG["level"], logging.INFO))

    # Only add handlers if the logger doesn't already have them (prevents duplicate logs)
    # This check is important when setup_logger is called multiple times for the same name
    if not logger.handlers:
        # Create a console handler that outputs log messages to the terminal (stdout)
        # Example: "2026-03-15 10:30:00 [INFO] resume_parser: Processing file..."
        console_handler = logging.StreamHandler(sys.stdout)

        # Create a formatter with our configured format and date format
        # Format example: "2026-03-15 10:30:00 [INFO] resume_parser: message here"
        formatter = logging.Formatter(
            fmt=LOG_CONFIG["format"],          # e.g., "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
            datefmt=LOG_CONFIG["date_format"]   # e.g., "%Y-%m-%d %H:%M:%S"
        )

        # Apply the formatter to our console handler
        console_handler.setFormatter(formatter)

        # Attach the console handler to the logger so messages go to terminal
        logger.addHandler(console_handler)

        # Optionally add a file handler to also write logs to a file
        # Useful for debugging issues after execution completes
        if LOG_CONFIG.get("log_to_file", False):
            # Create a file handler that writes logs to the configured file
            # Example: writes to "cv_sorter.log" in the current directory
            file_handler = logging.FileHandler(LOG_CONFIG["log_file_name"])

            # Apply the same formatter to the file handler for consistency
            file_handler.setFormatter(formatter)

            # Attach the file handler to the logger
            logger.addHandler(file_handler)

    # Return the fully configured logger instance
    return logger


# Create a module-level logger for this utils module itself
# Example: logger.info("Utility function called") -> logs from utils module
logger = setup_logger("utils")


# ============================================================================
# FUNCTION 2: validate_file
# ============================================================================
def validate_file(
    file_path: str,
    supported_formats: List[str],
    max_size_mb: float = None
) -> Tuple[bool, str]:
    """
    Validate a file exists, has a supported format, and is within size limits.

    Performs three checks:
    1. File existence - does the file actually exist on disk?
    2. Format check - is the file extension in the supported list?
    3. Size check - is the file within the maximum allowed size?

    Args:
        file_path (str): Absolute or relative path to the file.
                         Example: "./resumes/john_doe.pdf"
        supported_formats (List[str]): List of allowed extensions.
                                       Example: [".pdf", ".docx", ".txt"]
        max_size_mb (float, optional): Maximum allowed file size in MB.
                                       Example: 10.0 (for 10 MB limit)

    Returns:
        Tuple[bool, str]: (is_valid, message) - True with success message, or
                          False with a description of what went wrong.

    Example:
        >>> valid, msg = validate_file("resume.pdf", [".pdf", ".docx"], 10.0)
        >>> print(valid, msg)  # True, "File validation passed"
        >>> valid, msg = validate_file("photo.jpg", [".pdf", ".docx"], 10.0)
        >>> print(valid, msg)  # False, "Unsupported format: .jpg. Supported: .pdf, .docx"
    """
    # Check 1: Does the file exist on the filesystem?
    # os.path.exists returns True if the path points to an existing file or directory
    if not os.path.exists(file_path):
        # File not found - return failure with descriptive message
        return False, f"File not found: {file_path}"

    # Check 2: Is the file a regular file (not a directory or symlink)?
    # os.path.isfile returns True only for regular files, not directories
    if not os.path.isfile(file_path):
        # Path exists but is not a file (e.g., it's a directory)
        return False, f"Path is not a file: {file_path}"

    # Check 3: Is the file extension in the supported formats list?
    # os.path.splitext splits "resume.pdf" into ("resume", ".pdf")
    # [1] gets the extension part, .lower() normalizes case (e.g., ".PDF" -> ".pdf")
    file_extension = os.path.splitext(file_path)[1].lower()

    # Compare the file extension against the list of supported formats
    if file_extension not in supported_formats:
        # Unsupported format - tell the user what formats are accepted
        # Example: "Unsupported format: .jpg. Supported: .pdf, .docx, .txt"
        supported_str = ", ".join(supported_formats)  # Join list into readable string
        return False, f"Unsupported format: {file_extension}. Supported: {supported_str}"

    # Check 4: Is the file within the size limit (if a limit was specified)?
    if max_size_mb is not None:
        # os.path.getsize returns file size in bytes
        # Divide by (1024 * 1024) to convert bytes to megabytes
        # Example: 5242880 bytes / 1048576 = 5.0 MB
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)

        # Compare against the maximum allowed size
        if file_size_mb > max_size_mb:
            # File too large - report actual vs allowed size
            return False, f"File too large: {file_size_mb:.1f}MB (max: {max_size_mb}MB)"

    # All checks passed - file is valid
    return True, "File validation passed"


# ============================================================================
# FUNCTION 3: read_file_text
# ============================================================================
def read_file_text(file_path: str) -> Optional[str]:
    """
    Extract text content from a file based on its format (PDF, DOCX, or TXT).

    Uses appropriate libraries based on file extension:
    - PDF files: PyPDF2 library to extract text from each page
    - DOCX files: python-docx library to extract text from each paragraph
    - TXT files: Standard Python file I/O to read plain text

    Args:
        file_path (str): Path to the file to read.
                         Example: "./resumes/john_doe_resume.pdf"

    Returns:
        Optional[str]: Extracted text content, or None if extraction fails.

    Example:
        >>> text = read_file_text("./resumes/candidate_1.pdf")
        >>> print(text[:100])  # "John Doe | Software Engineer | john@email.com..."
        >>> text = read_file_text("./bad_file.xyz")
        >>> print(text)  # None (unsupported format)
    """
    # Get the file extension to determine which parsing method to use
    # Example: "./resumes/john.pdf" -> ".pdf"
    file_extension = os.path.splitext(file_path)[1].lower()

    try:
        # ----- PDF FILE HANDLING -----
        # PDF is the most common resume format; uses PyPDF2 for extraction
        if file_extension == ".pdf":
            # Import PyPDF2's PdfReader class for reading PDF files
            # PdfReader parses the PDF structure and provides access to pages
            from PyPDF2 import PdfReader

            # Create a PdfReader object that opens and parses the PDF file
            # Example: PdfReader("resume.pdf") -> object with .pages attribute
            reader = PdfReader(file_path)

            # Initialize an empty list to collect text from each page
            # We'll join all pages together at the end
            text_parts = []

            # Iterate through each page in the PDF document
            # Example: A 2-page resume has reader.pages = [Page1, Page2]
            for page_number, page in enumerate(reader.pages):
                # Extract text content from this specific page
                # extract_text() converts the PDF page content to plain text
                page_text = page.extract_text()

                # Only add non-empty page text (some pages may be images only)
                if page_text:
                    # Append the extracted text to our collection
                    text_parts.append(page_text)

                # Log progress for multi-page documents
                logger.debug(f"Extracted text from page {page_number + 1}/{len(reader.pages)}")

            # Join all page texts with newlines to create the complete document text
            # Example: ["Page 1 text", "Page 2 text"] -> "Page 1 text\nPage 2 text"
            full_text = "\n".join(text_parts)

            # Log successful extraction with character count
            logger.info(f"Extracted {len(full_text)} characters from PDF: {file_path}")

            # Return the complete extracted text
            return full_text

        # ----- DOCX FILE HANDLING -----
        # DOCX is Microsoft Word's Open XML format; uses python-docx for extraction
        elif file_extension in [".docx", ".doc"]:
            # Import the Document class from python-docx library
            # Document reads .docx files and provides paragraph-level access
            from docx import Document

            # Open and parse the DOCX file into a Document object
            # Example: Document("resume.docx") -> object with .paragraphs attribute
            doc = Document(file_path)

            # Initialize an empty list to collect text from each paragraph
            text_parts = []

            # Iterate through each paragraph in the Word document
            # A paragraph is a block of text (heading, bullet point, regular text, etc.)
            for paragraph in doc.paragraphs:
                # Only add non-empty paragraphs (skip blank lines in the document)
                if paragraph.text.strip():
                    # Append the paragraph text to our collection
                    text_parts.append(paragraph.text)

            # Also extract text from tables (some resumes use table-based layouts)
            # Tables contain rows and columns; we extract text from each cell
            for table in doc.tables:
                # Iterate through each row in the table
                for row in table.rows:
                    # Iterate through each cell in the row
                    for cell in row.cells:
                        # Only add non-empty cell text
                        if cell.text.strip():
                            text_parts.append(cell.text)

            # Join all text parts with newlines
            full_text = "\n".join(text_parts)

            # Log successful extraction
            logger.info(f"Extracted {len(full_text)} characters from DOCX: {file_path}")

            # Return the complete extracted text
            return full_text

        # ----- TXT FILE HANDLING -----
        # Plain text files are read directly using Python's built-in file I/O
        elif file_extension == ".txt":
            # Open the file in read mode with UTF-8 encoding
            # 'r' = read mode, encoding='utf-8' handles international characters
            with open(file_path, 'r', encoding='utf-8') as f:
                # Read the entire file content as a single string
                full_text = f.read()

            # Log successful extraction
            logger.info(f"Read {len(full_text)} characters from TXT: {file_path}")

            # Return the complete text content
            return full_text

        # ----- UNSUPPORTED FORMAT -----
        else:
            # Log a warning for unsupported file formats
            logger.warning(f"Unsupported file format: {file_extension} for {file_path}")
            return None

    except Exception as e:
        # Catch any exception that occurs during file reading
        # This includes: FileNotFoundError, PermissionError, corrupted files, etc.
        logger.error(f"Error reading file {file_path}: {str(e)}")
        return None


# ============================================================================
# FUNCTION 4: clean_text
# ============================================================================
def clean_text(text: str) -> str:
    """
    Clean and normalize extracted text by removing noise and extra whitespace.

    Performs the following cleaning operations:
    1. Replace multiple consecutive whitespace characters with single space
    2. Remove non-printable/control characters (except newlines and tabs)
    3. Normalize line endings (\\r\\n -> \\n)
    4. Strip leading and trailing whitespace
    5. Collapse multiple blank lines into at most two newlines

    Args:
        text (str): Raw text extracted from a document.
                    Example: "John  Doe\\n\\n\\n\\n  Software   Engineer  "

    Returns:
        str: Cleaned text with normalized whitespace.
             Example: "John Doe\\n\\nSoftware Engineer"

    Example:
        >>> raw = "John   Doe\\n\\n\\n\\nSkills:  Python,  Java  "
        >>> cleaned = clean_text(raw)
        >>> print(cleaned)  # "John Doe\\n\\nSkills: Python, Java"
    """
    # Step 1: Normalize line endings from Windows (\\r\\n) to Unix (\\n)
    # Windows uses \\r\\n for line breaks; we standardize to \\n for consistency
    text = text.replace('\r\n', '\n')

    # Step 2: Remove carriage returns that might exist without a newline
    # Some old Mac systems used \\r alone; we convert those to \\n
    text = text.replace('\r', '\n')

    # Step 3: Remove non-printable/control characters (ASCII 0-31) except:
    #   - \\n (newline, ASCII 10) - we want to keep line breaks
    #   - \\t (tab, ASCII 9) - we want to keep tabs for formatting
    # re.sub with character class [^\\S\\n\\t] would be complex; instead we use:
    # [^\x20-\x7E\n\t] matches any character NOT in printable ASCII range, newline, or tab
    text = re.sub(r'[^\x20-\x7E\n\t\u00A0-\uFFFF]', '', text)

    # Step 4: Replace multiple consecutive spaces/tabs (on the same line) with a single space
    # Example: "Python     Java" -> "Python Java"
    # (?!\\n) ensures we don't collapse newlines, only horizontal whitespace
    text = re.sub(r'[^\S\n]+', ' ', text)

    # Step 5: Collapse multiple blank lines (3+ newlines) into exactly two newlines
    # This preserves paragraph breaks while removing excessive vertical whitespace
    # Example: "Skills\\n\\n\\n\\n\\nExperience" -> "Skills\\n\\nExperience"
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Step 6: Strip leading and trailing whitespace from the entire text
    # Example: "  John Doe  " -> "John Doe"
    text = text.strip()

    # Return the cleaned text
    return text


# ============================================================================
# FUNCTION 5: safe_json_parse
# ============================================================================
def safe_json_parse(text: str) -> Optional[Dict]:
    """
    Safely parse a JSON string with multiple fallback strategies.

    LLMs sometimes return JSON wrapped in markdown code blocks or with
    trailing text. This function tries multiple parsing strategies:
    1. Direct parsing (standard json.loads)
    2. Extract JSON from markdown code blocks (```json ... ```)
    3. Find the first { ... } or [ ... ] block in the text
    4. Return None if all strategies fail

    Args:
        text (str): String that should contain JSON data.
                    Example: '```json\\n{"name": "John"}\\n```'

    Returns:
        Optional[Dict]: Parsed JSON as a Python dictionary, or None if parsing fails.

    Example:
        >>> result = safe_json_parse('{"name": "John", "age": 30}')
        >>> print(result)  # {"name": "John", "age": 30}
        >>> result = safe_json_parse('```json\\n{"skills": ["Python"]}\\n```')
        >>> print(result)  # {"skills": ["Python"]}
        >>> result = safe_json_parse("not json at all")
        >>> print(result)  # None
    """
    # Strategy 1: Try direct JSON parsing (works when LLM returns clean JSON)
    # json.loads converts a JSON string to a Python dictionary
    try:
        # Attempt to parse the entire text as JSON
        parsed = json.loads(text.strip())

        # Log successful direct parsing
        logger.debug("JSON parsed successfully with direct parsing")

        # Return the parsed dictionary
        return parsed

    except json.JSONDecodeError:
        # Direct parsing failed - text is not clean JSON, try other strategies
        logger.debug("Direct JSON parsing failed, trying fallback strategies")

    # Strategy 2: Extract JSON from markdown code blocks
    # LLMs often wrap JSON in ```json ... ``` or ``` ... ``` blocks
    # Example input: "Here's the result:\n```json\n{\"name\": \"John\"}\n```"
    try:
        # Use regex to find content between ```json and ``` markers
        # re.DOTALL makes . match newlines too (JSON spans multiple lines)
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)

        if json_match:
            # Extract the content inside the code block
            json_str = json_match.group(1).strip()

            # Try to parse the extracted JSON string
            parsed = json.loads(json_str)

            # Log successful code block extraction
            logger.debug("JSON extracted from markdown code block")

            # Return the parsed dictionary
            return parsed

    except (json.JSONDecodeError, AttributeError):
        # Code block extraction failed - try next strategy
        logger.debug("Markdown code block JSON extraction failed")

    # Strategy 3: Find the first JSON object ({...}) in the text
    # This handles cases where LLM adds explanatory text before/after JSON
    # Example input: "Here is the result: {\"name\": \"John\"} Hope this helps!"
    try:
        # Find the first opening brace and the last closing brace
        # This extracts the outermost JSON object from surrounding text
        first_brace = text.index('{')     # Find position of first {
        last_brace = text.rindex('}')      # Find position of last }

        # Extract the substring between the first { and last } (inclusive)
        json_str = text[first_brace:last_brace + 1]

        # Try to parse the extracted JSON string
        parsed = json.loads(json_str)

        # Log successful brace-based extraction
        logger.debug("JSON extracted using brace matching")

        # Return the parsed dictionary
        return parsed

    except (ValueError, json.JSONDecodeError):
        # Brace matching failed - no valid JSON found in the text
        logger.debug("Brace-matching JSON extraction failed")

    # Strategy 4: Find the first JSON array ([...]) in the text
    # Some responses return JSON arrays instead of objects
    try:
        # Find the first opening bracket and the last closing bracket
        first_bracket = text.index('[')    # Find position of first [
        last_bracket = text.rindex(']')     # Find position of last ]

        # Extract the substring between [ and ] (inclusive)
        json_str = text[first_bracket:last_bracket + 1]

        # Try to parse the extracted JSON string
        parsed = json.loads(json_str)

        # Log successful bracket-based extraction
        logger.debug("JSON extracted using bracket matching")

        # Return the parsed list
        return parsed

    except (ValueError, json.JSONDecodeError):
        # All strategies failed - the text doesn't contain valid JSON
        logger.warning("All JSON parsing strategies failed")
        logger.debug(f"Unparseable text (first 200 chars): {text[:200]}")

    # Return None to indicate that no valid JSON could be extracted
    return None


# ============================================================================
# FUNCTION 6: validate_resume_text
# ============================================================================
def validate_resume_text(text: str) -> Tuple[bool, str]:
    """
    Validate that extracted resume text meets minimum quality standards.

    Checks:
    1. Text is not None or empty
    2. Text length is above minimum threshold (not a corrupted/empty file)
    3. Text length is below maximum threshold (not a garbage extraction)

    Args:
        text (str): Extracted text from a resume file.
                    Example: "John Doe, Software Engineer, 5 years experience..."

    Returns:
        Tuple[bool, str]: (is_valid, message) - validation result with reason.

    Example:
        >>> valid, msg = validate_resume_text("John Doe, Software Engineer...")
        >>> print(valid)  # True
        >>> valid, msg = validate_resume_text("")
        >>> print(valid, msg)  # False, "Resume text is empty"
    """
    # Check 1: Text should not be None
    if text is None:
        return False, "Resume text extraction returned None (file may be corrupted or image-only)"

    # Check 2: Text should not be empty after stripping whitespace
    if not text.strip():
        return False, "Resume text is empty after extraction (file may contain only images)"

    # Check 3: Text should be above minimum length (catches corrupted files)
    # VALIDATION["min_resume_text_chars"] = 50 characters minimum
    if len(text.strip()) < VALIDATION["min_resume_text_chars"]:
        return False, (
            f"Resume text too short ({len(text.strip())} chars). "
            f"Minimum: {VALIDATION['min_resume_text_chars']} chars. "
            f"File may be corrupted or contain mostly images."
        )

    # Check 4: Text should be below maximum length (catches garbage extraction)
    # VALIDATION["max_resume_text_chars"] = 50000 characters maximum
    if len(text.strip()) > VALIDATION["max_resume_text_chars"]:
        return False, (
            f"Resume text too long ({len(text.strip())} chars). "
            f"Maximum: {VALIDATION['max_resume_text_chars']} chars. "
            f"File may contain excessive content."
        )

    # All checks passed - resume text is valid
    return True, "Resume text validation passed"


# ============================================================================
# FUNCTION 7: format_score
# ============================================================================
def format_score(score: float, max_score: float = 10.0) -> str:
    """
    Format a numerical score as a human-readable string with a visual bar.

    Creates a visual representation like: "7.50/10.00 [███████░░░] 75.0%"
    The bar uses filled blocks (█) for the score and empty blocks (░) for remaining.

    Args:
        score (float): The score value. Example: 7.5
        max_score (float): Maximum possible score. Example: 10.0

    Returns:
        str: Formatted score string with visual bar and percentage.

    Example:
        >>> print(format_score(7.5, 10.0))
        # "7.50/10.00 [███████░░░] 75.0%"
        >>> print(format_score(3.2, 10.0))
        # "3.20/10.00 [███░░░░░░░] 32.0%"
    """
    # Calculate the percentage (score / max * 100)
    # Example: 7.5 / 10.0 * 100 = 75.0%
    percentage = (score / max_score) * 100 if max_score > 0 else 0

    # Create a visual bar with 10 segments
    # Number of filled segments = round(score / max_score * 10)
    # Example: 7.5/10 * 10 = 7.5 -> round to 8 filled segments
    bar_length = 10  # Total number of segments in the visual bar
    filled = round((score / max_score) * bar_length) if max_score > 0 else 0  # Filled segments
    empty = bar_length - filled  # Empty/remaining segments

    # Build the visual bar using Unicode block characters
    # █ (U+2588) = filled block, ░ (U+2591) = light shade (empty)
    visual_bar = "█" * filled + "░" * empty

    # Format the complete string with score, bar, and percentage
    # Example: "7.50/10.00 [███████░░░] 75.0%"
    return f"{score:.2f}/{max_score:.2f} [{visual_bar}] {percentage:.1f}%"


# ============================================================================
# FUNCTION 8: print_header
# ============================================================================
def print_header(title: str, width: int = 70) -> None:
    """
    Print a formatted section header in the terminal output.

    Creates a visually distinct header like:
    ======================================================================
    >>>  CV SORTING RESULTS  <<<
    ======================================================================

    Args:
        title (str): The header text to display. Example: "CV SORTING RESULTS"
        width (int): Total width of the header in characters. Default: 70

    Returns:
        None (prints directly to stdout)

    Example:
        >>> print_header("CANDIDATE RANKINGS")
        # ======================================================================
        # >>>  CANDIDATE RANKINGS  <<<
        # ======================================================================
    """
    # Print a line of '=' characters spanning the full width
    print("=" * width)

    # Center the title text within the width, padded with spaces
    # f">>>  {title}  <<<" adds arrow decorations around the title
    centered_title = f">>>  {title}  <<<"

    # Center the decorated title within the specified width
    print(centered_title.center(width))

    # Print another line of '=' characters for the bottom border
    print("=" * width)


# ============================================================================
# FUNCTION 9: print_separator
# ============================================================================
def print_separator(char: str = "-", width: int = 70) -> None:
    """
    Print a horizontal separator line in the terminal output.

    Args:
        char (str): Character to use for the line. Default: "-"
                    Example: "-" produces "------", "=" produces "======"
        width (int): Width of the separator in characters. Default: 70

    Returns:
        None (prints directly to stdout)

    Example:
        >>> print_separator()       # prints: "----------------------------------------------------------------------"
        >>> print_separator("=")    # prints: "======================================================================"
        >>> print_separator("*", 40) # prints: "****************************************"
    """
    # Print the separator character repeated 'width' times
    print(char * width)


# ============================================================================
# FUNCTION 10: format_time_elapsed
# ============================================================================
def format_time_elapsed(seconds: float) -> str:
    """
    Format elapsed time in seconds to a human-readable string.

    Converts raw seconds into the most appropriate time unit:
    - Less than 1 second: shows milliseconds (e.g., "450.0ms")
    - Less than 60 seconds: shows seconds (e.g., "23.5s")
    - 60+ seconds: shows minutes and seconds (e.g., "2m 30.0s")

    Args:
        seconds (float): Elapsed time in seconds. Example: 125.7

    Returns:
        str: Human-readable time string.

    Example:
        >>> format_time_elapsed(0.45)   # "450.0ms"
        >>> format_time_elapsed(23.5)   # "23.50s"
        >>> format_time_elapsed(125.7)  # "2m 5.70s"
    """
    # Case 1: Sub-second durations -> show in milliseconds
    if seconds < 1:
        # Convert seconds to milliseconds (1 second = 1000 milliseconds)
        return f"{seconds * 1000:.1f}ms"

    # Case 2: Less than a minute -> show in seconds with 2 decimal places
    elif seconds < 60:
        return f"{seconds:.2f}s"

    # Case 3: One minute or more -> show in minutes and seconds
    else:
        # Integer division to get full minutes
        minutes = int(seconds // 60)
        # Modulo to get remaining seconds
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.2f}s"


# ============================================================================
# FUNCTION 11: export_results_json
# ============================================================================
def export_results_json(results: List[Dict], output_path: str) -> bool:
    """
    Export ranking results to a JSON file with proper formatting.

    Creates a well-formatted JSON file containing all candidate rankings,
    scores, explanations, and metadata. Uses 2-space indentation for
    readability.

    Args:
        results (List[Dict]): List of ranked candidate result dictionaries.
                              Each dict contains: name, scores, rank, etc.
        output_path (str): File path for the output JSON file.
                           Example: "./results/rankings.json"

    Returns:
        bool: True if export was successful, False otherwise.

    Example:
        >>> results = [{"rank": 1, "name": "John Doe", "score": 85.5}, ...]
        >>> success = export_results_json(results, "./output/rankings.json")
        >>> print(success)  # True
    """
    try:
        # Open the output file in write mode with UTF-8 encoding
        # 'w' = write mode (creates new file or overwrites existing)
        with open(output_path, 'w', encoding='utf-8') as f:
            # Write the results list as a JSON string to the file
            # indent=2: Pretty-print with 2-space indentation for readability
            # ensure_ascii=False: Allow Unicode characters (e.g., names with accents)
            # default=str: Convert any non-serializable objects to strings
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)

        # Log successful export with file path
        logger.info(f"Results exported to JSON: {output_path}")

        # Return True to indicate successful export
        return True

    except Exception as e:
        # Log the error with details
        logger.error(f"Failed to export results to JSON: {str(e)}")

        # Return False to indicate export failure
        return False


# ============================================================================
# FUNCTION 12: export_results_csv
# ============================================================================
def export_results_csv(results: List[Dict], output_path: str) -> bool:
    """
    Export ranking results to a CSV file for spreadsheet compatibility.

    Creates a CSV file with one row per candidate, including their rank,
    name, scores for each dimension, weighted total, and recommendation.
    Compatible with Excel, Google Sheets, and other spreadsheet tools.

    Args:
        results (List[Dict]): List of ranked candidate result dictionaries.
        output_path (str): File path for the output CSV file.
                           Example: "./results/rankings.csv"

    Returns:
        bool: True if export was successful, False otherwise.

    Example:
        >>> results = [{"rank": 1, "name": "John", "weighted_score": 85.5, ...}]
        >>> success = export_results_csv(results, "./output/rankings.csv")
        >>> print(success)  # True (creates rankings.csv with header row + data)
    """
    try:
        # Define the column headers for the CSV file
        # These map to the keys in each result dictionary
        headers = [
            "Rank",               # Candidate's position in the ranking (1 = best)
            "Candidate Name",     # Full name of the candidate
            "Weighted Score (%)", # Overall weighted percentage score
            "Skills (0-10)",      # Technical skills dimension score
            "Experience (0-10)",  # Experience relevance dimension score
            "Education (0-10)",   # Education alignment dimension score
            "Domain (0-10)",      # Domain knowledge dimension score
            "Certifications (0-10)",  # Certifications dimension score
            "Soft Skills (0-10)", # Soft skills dimension score
            "Recommendation",     # Fit recommendation (STRONG_FIT, GOOD_FIT, etc.)
            "Summary",            # Brief overall assessment summary
        ]

        # Open the output file in write mode with UTF-8 encoding
        # newline='' prevents extra blank lines on Windows (CSV writer handles newlines)
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            # Create a CSV writer object that will handle proper escaping/quoting
            writer = csv.writer(f)

            # Write the header row first
            writer.writerow(headers)

            # Write one row per candidate in the results list
            for result in results:
                # Extract scores dictionary (contains per-dimension scores)
                # Use .get() with default 0 to handle missing keys gracefully
                scores = result.get("scores", {})

                # Create a row list matching the header column order
                row = [
                    result.get("rank", "N/A"),                     # Rank position
                    result.get("name", "Unknown"),                  # Candidate name
                    f"{result.get('weighted_score', 0):.1f}",      # Weighted score (1 decimal)
                    scores.get("skills", 0),                        # Skills score
                    scores.get("experience", 0),                    # Experience score
                    scores.get("education", 0),                     # Education score
                    scores.get("domain_knowledge", 0),              # Domain score
                    scores.get("certifications", 0),                # Certifications score
                    scores.get("soft_skills", 0),                   # Soft skills score
                    result.get("recommendation", "N/A"),            # Recommendation
                    result.get("overall_summary", "")[:200],        # Summary (truncated)
                ]

                # Write this candidate's row to the CSV
                writer.writerow(row)

        # Log successful export
        logger.info(f"Results exported to CSV: {output_path}")

        # Return True to indicate successful export
        return True

    except Exception as e:
        # Log the error with details
        logger.error(f"Failed to export results to CSV: {str(e)}")

        # Return False to indicate export failure
        return False


# ============================================================================
# FUNCTION 13: get_files_from_directory
# ============================================================================
def get_files_from_directory(
    directory_path: str,
    supported_formats: List[str]
) -> List[str]:
    """
    Scan a directory and return paths of all files with supported formats.

    Recursively searches the given directory for files matching the supported
    format extensions. Returns a sorted list of absolute file paths.

    Args:
        directory_path (str): Path to the directory to scan.
                              Example: "./resumes/"
        supported_formats (List[str]): List of allowed file extensions.
                                       Example: [".pdf", ".docx", ".txt"]

    Returns:
        List[str]: Sorted list of absolute file paths matching the formats.

    Example:
        >>> files = get_files_from_directory("./resumes/", [".pdf", ".docx"])
        >>> print(files)
        # ["./resumes/alice.pdf", "./resumes/bob.docx", "./resumes/charlie.pdf"]
    """
    # Initialize an empty list to collect matching file paths
    matched_files = []

    # Check if the directory exists before scanning
    if not os.path.isdir(directory_path):
        # Log warning and return empty list if directory doesn't exist
        logger.warning(f"Directory not found: {directory_path}")
        return matched_files

    # Walk through the directory tree (including subdirectories)
    # os.walk yields (dirpath, dirnames, filenames) for each directory
    for root, dirs, files in os.walk(directory_path):
        # Iterate through each file in the current directory
        for filename in files:
            # Get the file extension in lowercase
            # Example: "Resume.PDF" -> ".pdf"
            file_ext = os.path.splitext(filename)[1].lower()

            # Check if this file's extension is in our supported formats list
            if file_ext in supported_formats:
                # Build the full absolute path to the file
                full_path = os.path.join(root, filename)

                # Add the file path to our collection
                matched_files.append(full_path)

                # Log each discovered file
                logger.debug(f"Found supported file: {full_path}")

    # Sort the file paths alphabetically for consistent ordering
    matched_files.sort()

    # Log the total count of discovered files
    logger.info(f"Found {len(matched_files)} supported files in {directory_path}")

    # Return the sorted list of file paths
    return matched_files


# ============================================================================
# FUNCTION 14: truncate_text
# ============================================================================
def truncate_text(text: str, max_length: int = 500, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length, adding a suffix if truncated.

    Useful for displaying previews of long text in terminal output or
    limiting text length before sending to an LLM with token constraints.

    Args:
        text (str): Text to potentially truncate.
                    Example: "A very long resume text that goes on and on..."
        max_length (int): Maximum allowed length. Default: 500 characters.
        suffix (str): String to append if truncated. Default: "..."

    Returns:
        str: Original text if within limit, or truncated text with suffix.

    Example:
        >>> truncate_text("Hello World", 20)     # "Hello World" (unchanged, < 20)
        >>> truncate_text("Hello World", 8)       # "Hello..." (truncated to 8)
        >>> truncate_text("ABCDEFGHIJ", 7, "~")   # "ABCDEF~"  (truncated with ~ suffix)
    """
    # Check if the text is already within the maximum length
    if len(text) <= max_length:
        # No truncation needed - return original text unchanged
        return text

    # Calculate how many characters of the original text to keep
    # Subtract suffix length to ensure total length doesn't exceed max_length
    # Example: max_length=10, suffix="..." (len 3) -> keep 7 chars of original
    keep_length = max_length - len(suffix)

    # Truncate the text and append the suffix
    # Example: "Hello World"[:7] + "..." = "Hello W..."
    return text[:keep_length] + suffix
