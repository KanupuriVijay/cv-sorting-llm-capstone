"""
main.py - Main Entry Point for CV Sorting using LLMs (Capstone Project CS[02])
================================================================================
This is the primary entry point for the CV Sorting pipeline. It orchestrates
the complete workflow from resume/job description input to ranked output.

Project: CV Sorting using LLMs (Capstone_Project-CS[02])
Objective: Automated ranking of candidate resumes for specific job requirements
           using Large Language Models.

Two LLMs Used (from DIFFERENT PROVIDERS, as required by project guidelines):
    1. Google Gemini 2.5 Flash (Google DeepMind, via Google AI API) → PARSING
       Architecture: Mixture-of-Experts (MoE) Transformer with native JSON mode
       Why this model for parsing:
         - ExtractBench (KDD 2026) #1 for document→JSON extraction (71% validity)
         - Native JSON response mode guarantees valid JSON at API level
         - MoE activates specialized experts for dates, skills, education formats
         - 1M token context window handles even the longest resumes
         - NOT used for matching — MoE has less reasoning depth per token
    2. Llama 3.3 70B (Meta, via Groq API) → MATCHING & RANKING
       Architecture: Dense Transformer with Grouped Query Attention (GQA)
       Why this model for matching:
         - 70B parameters = deep multi-criteria reasoning across 6 dimensions
         - GQA = fast inference (~0.8s/call) via Groq's LPU hardware
         - Meta's RLHF excels at analytical/comparative evaluation tasks
         - Different provider (Meta/Groq vs Google) = independent evaluation
         - NOT used for parsing — lacks native JSON mode, may wrap in markdown

Pipeline Architecture:
    ┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
    │  1. PARSE    │     │  2. PARSE    │     │  3. MATCH    │     │  4. RANK     │
    │  Resumes     │────▶│  Job Desc    │────▶│  Candidates  │────▶│  & Export    │
    │  (Gemini 2.5 │     │  (Gemini 2.5 │     │  (Llama 3.3  │     │  Results     │
    │   Flash)     │     │   Flash)     │     │   70B)       │     │              │
    └──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘

Usage (Terminal):
    # Basic usage with resume directory and job description file:
    python main.py --resumes ./resumes/ --job ./job_description.txt \\
                   --gemini-key AIza_xxx --groq-key gsk_xxx

    # Using environment variables for API keys:
    export GEMINI_API_KEY=AIza_xxx
    export GROQ_API_KEY=gsk_xxx
    python main.py --resumes ./resumes/ --job ./job_description.txt

    # With export options:
    python main.py --resumes ./resumes/ --job ./job_description.txt \\
                   --gemini-key AIza_xxx --groq-key gsk_xxx \\
                   --export json --output ./results/rankings.json

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# IMPORTS
# ============================================================================

import os         # Operating system interface for file/path operations
import sys        # System-specific parameters (exit codes, command-line args)
import argparse   # Command-line argument parsing (standard library)
import time       # Time utilities for measuring total pipeline execution
import json       # JSON encoding/decoding for data serialization

# Type hints for function signatures and return types
from typing import Optional, Dict, List, Any

# Import configuration: model settings, format constants, validation rules
from config import (
    LLM_CONFIG,                  # LLM model configurations
    SUPPORTED_RESUME_FORMATS,    # Allowed resume file extensions
    SUPPORTED_JD_FORMATS,        # Allowed job description file extensions
    SCORING_WEIGHTS,             # Scoring dimension weights
    SCORING_LABELS,              # Human-readable dimension labels
    OUTPUT_CONFIG,               # Output display/export settings
    VALIDATION,                  # Input validation constants
)

# Import utility functions for logging, file operations, and display
from utils import (
    setup_logger,               # Create a named logger instance
    get_files_from_directory,   # Scan directory for supported files
    validate_file,              # Validate file existence and format
    print_header,               # Print formatted section headers
    print_separator,            # Print horizontal separators
    format_time_elapsed,        # Format seconds to human-readable string
)

# Import the LLM engine factory and API key validator
from llm_engine import (
    create_engine,              # Factory function to create LLM engines
    validate_api_keys,          # Validate both Gemini + Groq API keys
)

# Import the resume parser for converting files to structured data
from resume_parser import ResumeParser  # Parses resumes using Gemini 2.5 Flash

# Import the job description parser
from job_parser import JobParser  # Parses job descriptions using Gemini 2.5 Flash

# Import the candidate-job matcher
from matcher import CandidateJobMatcher  # Matches candidates using Llama 3.3 70B

# Import the candidate ranker for final ranking and output
from ranker import CandidateRanker  # Ranks and exports results

# Import the TF-IDF similarity scorer for baseline NLP scoring
from similarity_scorer import SimilarityScorer  # TF-IDF cosine similarity

# Import the visualization module for charts
from visualizer import ResultVisualizer  # Bar chart + radar charts

# Import the LLM comparison module for empirical model validation
from llm_comparison import LLMComparator  # Head-to-head LLM comparison

# Import the report generator for PDF output
from report_generator import ReportGenerator  # 3-page PDF report

# Create a module-level logger for main pipeline operations
logger = setup_logger("main")


# ============================================================================
# FUNCTION 1: create_argument_parser
# ============================================================================
def create_argument_parser() -> argparse.ArgumentParser:
    """
    Create and configure the command-line argument parser.

    Defines all CLI arguments for the CV sorting pipeline:
    - Required: resume paths, job description path
    - API keys: Gemini key + Groq key (arguments or environment variables)
    - Optional: export format, output path, verbosity

    Returns:
        argparse.ArgumentParser: Configured argument parser.

    Example:
        >>> parser = create_argument_parser()
        >>> args = parser.parse_args(["--resumes", "./resumes/", "--job", "jd.txt",
        ...                           "--gemini-key", "AIza_xxx", "--groq-key", "gsk_xxx"])
        >>> print(args.resumes)      # ["./resumes/"]
        >>> print(args.job)          # "jd.txt"
        >>> print(args.gemini_key)   # "AIza_xxx"
        >>> print(args.groq_key)     # "gsk_xxx"
    """
    # Create the main argument parser with program description
    # description: Shown when user runs "python main.py --help"
    parser = argparse.ArgumentParser(
        # Program name shown in help output
        prog="CV Sorter",

        # Detailed description of what the program does
        description=(
            "CV Sorting using LLMs - Automated candidate resume ranking system.\n"
            "Uses Google Gemini 2.5 Flash for parsing and Meta Llama 3.3 70B for matching.\n"
            "Evaluates candidates across 6 dimensions and produces ranked results."
        ),

        # Additional text shown after the arguments in help output
        epilog=(
            "Examples:\n"
            "  python main.py --resumes ./resumes/ --job jd.txt --gemini-key AIza_xxx --groq-key gsk_xxx\n"
            "  python main.py --resumes r1.pdf r2.pdf --job jd.txt --export csv --output results.csv\n"
        ),

        # Use RawDescriptionHelpFormatter to preserve formatting in description/epilog
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ---- Required Arguments Group ----
    # These arguments must be provided for the pipeline to run
    required_group = parser.add_argument_group("Required Arguments")

    # --resumes: Path(s) to resume files or directory containing resumes
    # nargs='+' means one or more values are accepted
    # Example: --resumes ./resumes/  OR  --resumes a.pdf b.pdf c.pdf
    required_group.add_argument(
        "--resumes",
        type=str,
        nargs="+",  # Accept one or more paths
        required=True,
        help=(
            "Path(s) to resume files or a directory containing resumes. "
            "Supports: PDF, DOCX, TXT. "
            "Examples: --resumes ./resumes/ OR --resumes a.pdf b.docx c.txt"
        ),
    )

    # --job: Path to job description file OR raw text
    # Example: --job ./job_descriptions/senior_swe.txt
    required_group.add_argument(
        "--job",
        type=str,
        required=True,
        help=(
            "Path to job description file (PDF/DOCX/TXT) OR raw text in quotes. "
            "Example: --job ./jd/swe.txt OR --job 'Senior Python Developer needed...'"
        ),
    )

    # ---- API Key Arguments Group ----
    # TWO different API keys needed for TWO different LLM providers
    api_group = parser.add_argument_group(
        "API Keys",
        "Provide via arguments or set environment variables: GEMINI_API_KEY, GROQ_API_KEY. "
        "Two keys needed: Google Gemini (parsing) + Groq/Llama (matching)."
    )

    # --gemini-key: Google Gemini API key for parsing (LLM 1)
    api_group.add_argument(
        "--gemini-key",
        type=str,
        default=None,
        help=(
            "Google Gemini API key (for parsing with Gemini 2.5 Flash). "
            "Get free at: https://aistudio.google.com/apikey "
            "Or set env var: GEMINI_API_KEY"
        ),
    )

    # --groq-key: Groq API key for matching (LLM 2)
    api_group.add_argument(
        "--groq-key",
        type=str,
        default=None,
        help=(
            "Groq API key (for matching with Llama 3.3 70B). "
            "Get free at: https://console.groq.com/keys "
            "Or set env var: GROQ_API_KEY"
        ),
    )

    # --api-key: Kept as backward compatibility alias
    api_group.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Alias for --groq-key (backward compatibility).",
    )

    # ---- Output Options Group ----
    output_group = parser.add_argument_group("Output Options")

    # --export: Output format for results file
    # choices restricts to valid formats
    output_group.add_argument(
        "--export",
        type=str,
        choices=["json", "csv", "both"],  # Allowed export formats
        default="json",
        help="Export format for results. Default: json. Use 'both' for JSON+CSV.",
    )

    # --output: Output file path (auto-generated if not specified)
    output_group.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path. Default: auto-generated based on format.",
    )

    # --no-details: Skip detailed per-candidate display (summary only)
    output_group.add_argument(
        "--no-details",
        action="store_true",
        default=False,
        help="Show only summary ranking, skip detailed per-candidate breakdown.",
    )

    # --no-comparative: Skip LLM comparative ranking analysis
    output_group.add_argument(
        "--no-comparative",
        action="store_true",
        default=False,
        help="Skip the LLM-based comparative ranking analysis (faster).",
    )

    # Return the configured parser
    return parser


# ============================================================================
# FUNCTION 2: resolve_api_keys
# ============================================================================
def resolve_api_keys(args: argparse.Namespace) -> tuple:
    """
    Resolve both API keys (Gemini + Groq) from arguments or environment variables.

    Since we use TWO LLMs from DIFFERENT providers, we need TWO API keys.
    Each key is checked in this priority order:
    1. Command-line argument
    2. Environment variable

    Args:
        args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        tuple: (gemini_key, groq_key) - Both API keys or None if not found.

    Example:
        >>> gemini_key, groq_key = resolve_api_keys(args)
        >>> print(gemini_key)  # "AIzaSyAV11NK6..." (from --gemini-key or GEMINI_API_KEY)
        >>> print(groq_key)    # "gsk_xxx" (from --groq-key or GROQ_API_KEY)
    """
    # ---- Resolve Gemini API key ----
    # Priority 1: --gemini-key argument
    gemini_key = args.gemini_key

    # Priority 2: GEMINI_API_KEY environment variable
    if not gemini_key:
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if gemini_key:
            logger.info("Gemini API key loaded from GEMINI_API_KEY environment variable")
        else:
            logger.warning("Gemini API key not found in arguments or environment")
    else:
        logger.info("Gemini API key provided via --gemini-key argument")

    # ---- Resolve Groq API key ----
    # Priority 1: --groq-key argument
    groq_key = args.groq_key

    # Priority 2: --api-key argument (backward compatibility)
    if not groq_key:
        groq_key = args.api_key

    # Priority 3: GROQ_API_KEY environment variable
    if not groq_key:
        groq_key = os.environ.get("GROQ_API_KEY")
        if groq_key:
            logger.info("Groq API key loaded from GROQ_API_KEY environment variable")
        else:
            logger.warning("Groq API key not found in arguments or environment")
    else:
        logger.info("Groq API key provided via command-line argument")

    # Return both resolved keys
    return gemini_key, groq_key


# ============================================================================
# FUNCTION 3: resolve_resume_paths
# ============================================================================
def resolve_resume_paths(resume_args: list) -> List[str]:
    """
    Resolve resume paths from the --resumes argument.

    Handles two input modes:
    1. Directory path: Scans directory for all supported resume files
    2. Individual files: Returns the list of file paths directly

    Args:
        resume_args (list): List of paths from --resumes argument.
                            Example: ["./resumes/"] or ["a.pdf", "b.docx"]

    Returns:
        List[str]: List of individual resume file paths.

    Example:
        >>> # Directory mode:
        >>> paths = resolve_resume_paths(["./resumes/"])
        >>> print(paths)  # ["./resumes/alice.pdf", "./resumes/bob.docx", ...]
        >>>
        >>> # Individual files mode:
        >>> paths = resolve_resume_paths(["alice.pdf", "bob.docx"])
        >>> print(paths)  # ["alice.pdf", "bob.docx"]
    """
    # Initialize list to collect all resume file paths
    all_paths = []

    # Process each path in the resume arguments
    for path in resume_args:
        # Check if this path is a directory
        if os.path.isdir(path):
            # Directory mode: scan for all supported resume files
            logger.info(f"Scanning directory for resumes: {path}")

            # Use get_files_from_directory to find all supported files
            found_files = get_files_from_directory(path, SUPPORTED_RESUME_FORMATS)

            # Add all found files to our collection
            all_paths.extend(found_files)

            # Log how many files were found in this directory
            logger.info(f"Found {len(found_files)} resume files in: {path}")

        elif os.path.isfile(path):
            # Individual file mode: add the file path directly
            all_paths.append(path)
            logger.debug(f"Added resume file: {path}")

        else:
            # Path doesn't exist - log warning but continue
            logger.warning(f"Resume path not found (skipping): {path}")

    # Validate that we found at least one resume file
    if not all_paths:
        logger.error("No resume files found. Check the --resumes path(s).")

    # Log total count
    logger.info(f"Total resume files to process: {len(all_paths)}")

    # Return the list of file paths
    return all_paths


# ============================================================================
# FUNCTION 4: resolve_job_description
# ============================================================================
def resolve_job_description(
    job_arg: str,
    job_parser: "JobParser"
) -> Optional[Dict[str, Any]]:
    """
    Resolve and parse the job description from file path or raw text.

    Determines if the --job argument is a file path or raw text, then
    parses it accordingly using the JobParser.

    Args:
        job_arg (str): Job description file path or raw text.
                       Example: "./jd/swe.txt" or "We need a Python developer..."
        job_parser (JobParser): Initialized JobParser instance.

    Returns:
        Optional[Dict]: Parsed job description dictionary, or None if parsing fails.

    Example:
        >>> # File mode:
        >>> job = resolve_job_description("./jd/swe.txt", parser)
        >>> print(job["job_title"])  # "Senior Software Engineer"
        >>>
        >>> # Text mode:
        >>> job = resolve_job_description("Python dev needed, 5+ years", parser)
        >>> print(job["required_skills"])  # ["Python"]
    """
    # Check if the argument is a file path (file exists on disk)
    if os.path.isfile(job_arg):
        # File mode: parse from file
        logger.info(f"Parsing job description from file: {job_arg}")
        return job_parser.parse_from_file(job_arg)

    else:
        # Text mode: the argument is raw text (or file not found)
        # Check if it might be a file path that doesn't exist
        if len(job_arg) < 100 and ("." in job_arg or "/" in job_arg or "\\" in job_arg):
            # Looks like a file path but file wasn't found
            logger.warning(
                f"'{job_arg}' looks like a file path but the file wasn't found. "
                f"Treating as raw text input."
            )

        # Parse from raw text
        logger.info(f"Parsing job description from text input ({len(job_arg)} chars)")
        return job_parser.parse_from_text(job_arg)


# ============================================================================
# FUNCTION 5: display_pipeline_summary
# ============================================================================
def display_pipeline_summary(
    resume_count: int,
    parsed_count: int,
    matched_count: int,
    total_time: float,
    gemini_stats: Dict,
    llama_stats: Dict,
) -> None:
    """
    Display a summary of the entire pipeline execution.

    Shows statistics about each stage: parsing, matching, ranking,
    along with LLM usage stats and total execution time.

    Args:
        resume_count (int): Total number of resume files found.
        parsed_count (int): Number successfully parsed.
        matched_count (int): Number successfully matched.
        total_time (float): Total pipeline execution time in seconds.
        gemini_stats (Dict): Gemini 2.5 Flash engine usage statistics.
        llama_stats (Dict): Llama 3.3 70B engine usage statistics.

    Returns:
        None (prints to stdout)

    Example:
        >>> display_pipeline_summary(10, 9, 9, 45.3, gemini_stats, llama_stats)
        # Prints formatted pipeline summary to terminal
    """
    # Print pipeline summary header
    print()
    print_header("PIPELINE EXECUTION SUMMARY")

    # Print stage statistics
    print(f"\n  Pipeline Stages:")
    print(f"    1. Resume Files Found:    {resume_count}")
    print(f"    2. Resumes Parsed:        {parsed_count}/{resume_count} "
          f"({parsed_count/resume_count*100:.0f}% success)" if resume_count > 0 else "")
    print(f"    3. Candidates Matched:    {matched_count}/{parsed_count}")
    print(f"    4. Final Rankings:        {matched_count} candidates ranked")

    # Print LLM usage statistics
    print(f"\n  LLM Usage Statistics:")
    print(f"    LLM 1 - Gemini 2.5 Flash (Google DeepMind) [Parsing]:")
    print(f"      - API Calls:     {gemini_stats.get('call_count', 0)}")
    print(f"      - Total Time:    {gemini_stats.get('total_time_seconds', 0):.2f}s")
    print(f"      - Avg per Call:  {gemini_stats.get('avg_time_seconds', 0):.2f}s")
    print(f"    LLM 2 - Llama 3.3 70B (Meta) via Groq [Matching]:")
    print(f"      - API Calls:     {llama_stats.get('call_count', 0)}")
    print(f"      - Total Time:    {llama_stats.get('total_time_seconds', 0):.2f}s")
    print(f"      - Avg per Call:  {llama_stats.get('avg_time_seconds', 0):.2f}s")

    # Print total execution time
    print(f"\n  Total Execution Time: {format_time_elapsed(total_time)}")
    print_separator("=")


# ============================================================================
# FUNCTION 6: run_pipeline (Main Pipeline Orchestrator)
# ============================================================================
def run_pipeline(args: argparse.Namespace) -> int:
    """
    Execute the complete CV sorting pipeline.

    This is the main orchestrator function that runs all 4 stages:
    1. Parse resumes (using Google Gemini 2.5 Flash)
    2. Parse job description (using Google Gemini 2.5 Flash)
    3. Match candidates to job (using Meta Llama 3.3 70B via Groq)
    4. Rank and export results

    Args:
        args (argparse.Namespace): Parsed command-line arguments containing:
            - resumes: list of resume paths/directories
            - job: job description file path or text
            - gemini_key: Google Gemini API key
            - groq_key: Groq API key
            - export: export format (json/csv/both)
            - output: output file path
            - no_details: skip detailed display
            - no_comparative: skip comparative analysis

    Returns:
        int: Exit code (0 = success, 1 = error)

    Example:
        >>> args = parser.parse_args([...])
        >>> exit_code = run_pipeline(args)
        >>> sys.exit(exit_code)  # 0 for success, 1 for failure
    """
    # ========================================================================
    # Record pipeline start time for total execution measurement
    # ========================================================================
    pipeline_start = time.time()

    # Print the welcome banner
    print_header("CV SORTING USING LLMs - Capstone Project CS[02]")
    print("\n  Automated Candidate Resume Ranking System")
    print("  LLM 1: Gemini 2.5 Flash (Google DeepMind) - Parsing & Extraction")
    print("  LLM 2: Llama 3.3 70B (Meta) via Groq - Matching & Ranking")
    print()

    # ========================================================================
    # STAGE 0: Resolve API Keys and Initialize Engines
    # ========================================================================
    print_separator()
    print("  STAGE 0: Initializing Dual LLM Engines (2 Providers)")
    print_separator()

    # Resolve both API keys (Gemini + Groq)
    gemini_key, groq_key = resolve_api_keys(args)

    # Validate both API keys
    if not validate_api_keys(gemini_key, groq_key):
        print("\n  ERROR: Both API keys are required (Gemini + Groq).")
        print("  Provide via arguments or set environment variables:")
        print("    --gemini-key AIza_xxx  OR  export GEMINI_API_KEY=AIza_xxx")
        print("    --groq-key gsk_xxx    OR  export GROQ_API_KEY=gsk_xxx")
        print("  Get free keys at:")
        print("    Gemini: https://aistudio.google.com/apikey")
        print("    Groq:   https://console.groq.com/keys")
        return 1  # Exit with error code

    # Create LLM 1: Gemini 2.5 Flash engine (for resume & JD parsing)
    print("\n  Initializing LLM 1: Gemini 2.5 Flash (Google DeepMind) for parsing...")
    try:
        gemini_engine = create_engine("gemini_flash", api_key=gemini_key)
        print("  ✓ LLM 1 (Gemini 2.5 Flash) initialized successfully")
    except Exception as e:
        print(f"  ✗ Failed to initialize Gemini engine: {str(e)}")
        return 1

    # Create LLM 2: Llama 3.3 70B engine (for matching & ranking)
    print("  Initializing LLM 2: Llama 3.3 70B (Meta) via Groq for matching...")
    try:
        llama_engine = create_engine("groq_llama", api_key=groq_key)
        print("  ✓ LLM 2 (Llama 3.3 70B) initialized successfully")
    except Exception as e:
        print(f"  ✗ Failed to initialize Llama engine: {str(e)}")
        return 1

    # ========================================================================
    # STAGE 1: Parse Resumes
    # ========================================================================
    print()
    print_separator()
    print("  STAGE 1: Parsing Resumes (using LLM 1: Gemini 2.5 Flash)")
    print_separator()

    # Resolve resume file paths from arguments
    resume_paths = resolve_resume_paths(args.resumes)

    # Check if any resumes were found
    if not resume_paths:
        print("\n  ERROR: No resume files found. Check the --resumes path(s).")
        print(f"  Supported formats: {', '.join(SUPPORTED_RESUME_FORMATS)}")
        return 1

    # Validate number of resumes against maximum
    if len(resume_paths) > VALIDATION["max_candidates"]:
        print(f"\n  WARNING: Found {len(resume_paths)} resumes, "
              f"processing first {VALIDATION['max_candidates']}")
        resume_paths = resume_paths[:VALIDATION["max_candidates"]]

    # Print discovered files
    print(f"\n  Found {len(resume_paths)} resume file(s):")
    for i, path in enumerate(resume_paths, 1):
        print(f"    {i}. {os.path.basename(path)}")

    # Initialize the resume parser with Gemini engine
    resume_parser = ResumeParser(llm_engine=gemini_engine)

    # Parse all resumes
    print(f"\n  Parsing {len(resume_paths)} resumes using Gemini 2.5 Flash...")
    parsed_resumes = resume_parser.parse_multiple_resumes(resume_paths)

    # Check if any resumes were successfully parsed
    if not parsed_resumes:
        print("\n  ERROR: No resumes could be parsed. Check file formats and content.")
        return 1

    # Print parsing summary
    parse_stats = resume_parser.get_parsing_stats()
    print(f"\n  Resume Parsing Summary:")
    print(f"    Parsed: {parse_stats['parsed_count']}/{parse_stats['total_attempted']}")
    print(f"    Success Rate: {parse_stats['success_rate']}")

    # ========================================================================
    # STAGE 2: Parse Job Description
    # ========================================================================
    print()
    print_separator()
    print("  STAGE 2: Parsing Job Description (using LLM 1: Gemini 2.5 Flash)")
    print_separator()

    # Initialize the job parser with Gemini engine
    job_parser = JobParser(llm_engine=gemini_engine)

    # Parse the job description
    print(f"\n  Parsing job description: {args.job}")
    parsed_job = resolve_job_description(args.job, job_parser)

    # Check if job description was successfully parsed
    if not parsed_job:
        print("\n  ERROR: Failed to parse job description. Check the file/text.")
        return 1

    # Print parsed job summary
    print(f"\n  Job Description Parsed Successfully:")
    print(f"    Title: {parsed_job.get('job_title', 'N/A')}")
    print(f"    Required Skills: {', '.join(parsed_job.get('required_skills', []))}")
    print(f"    Preferred Skills: {', '.join(parsed_job.get('preferred_skills', []))}")
    print(f"    Min Experience: {parsed_job.get('min_experience_years', 'N/A')} years")
    print(f"    Education: {parsed_job.get('required_education', {}).get('minimum_degree', 'N/A')}")

    # ========================================================================
    # STAGE 3: Match Candidates to Job
    # ========================================================================
    print()
    print_separator()
    print("  STAGE 3: Matching Candidates (using LLM 2: Llama 3.3 70B via Groq)")
    print_separator()

    # Initialize the matcher with Llama engine
    matcher = CandidateJobMatcher(llama_engine=llama_engine)

    # Match all candidates against the job description
    print(f"\n  Evaluating {len(parsed_resumes)} candidates using Llama 3.3 70B...")
    match_results = matcher.match_all_candidates(parsed_resumes, parsed_job)

    # Check if any matches were successful
    if not match_results:
        print("\n  ERROR: No candidates could be matched. Check API connectivity.")
        return 1

    # Print matching summary
    match_stats = matcher.get_matching_stats()
    print(f"\n  Matching Summary:")
    print(f"    Matched: {len(match_results)}/{len(parsed_resumes)} candidates")

    # ========================================================================
    # STAGE 4: Rank and Display Results
    # ========================================================================
    print()
    print_separator()
    print("  STAGE 4: Ranking Candidates & Generating Results")
    print_separator()

    # Initialize the ranker with Llama engine (for comparative analysis)
    ranker = CandidateRanker(llama_engine=llama_engine)

    # Rank candidates (with optional comparative analysis)
    use_comparative = not args.no_comparative
    ranked_results = ranker.rank_candidates(
        match_results=match_results,
        job_data=parsed_job,
        use_comparative=use_comparative,
    )

    # Display results in terminal
    show_details = not args.no_details
    ranker.display_results(ranked_results, parsed_job, show_details=show_details)

    # ========================================================================
    # STAGE 5: TF-IDF Similarity Scoring (Baseline NLP)
    # ========================================================================
    print()
    print_separator()
    print("  STAGE 5: TF-IDF Similarity Scoring (Non-LLM Baseline)")
    print_separator()

    # Initialize the TF-IDF similarity scorer
    tfidf_scorer = SimilarityScorer()

    # Compute TF-IDF similarity for all candidates
    print(f"\n  Computing TF-IDF cosine similarity for {len(parsed_resumes)} candidates...")
    tfidf_results = tfidf_scorer.compute_batch_similarity(parsed_resumes, parsed_job)

    # Display TF-IDF results
    print(f"\n  TF-IDF Similarity Results (Baseline):")
    for result in tfidf_results:
        name = result.get("name", "Unknown")
        sim_pct = result.get("similarity_percentage", 0)
        skills_sim = result.get("skills_similarity", 0)
        top_terms = ", ".join(result.get("top_matching_terms", [])[:5])
        print(f"    {name}: {sim_pct:.1f}% overall | Skills: {skills_sim:.2f} | "
              f"Top terms: {top_terms}")

    # Add TF-IDF scores to ranked results for hybrid scoring
    # Create a lookup by candidate name
    tfidf_lookup = {r["name"]: r for r in tfidf_results}
    for result in ranked_results:
        name = result.get("name", "Unknown")
        if name in tfidf_lookup:
            tfidf_data = tfidf_lookup[name]
            result["tfidf_similarity"] = tfidf_data["overall_similarity"]
            result["tfidf_skills_similarity"] = tfidf_data["skills_similarity"]
            result["top_matching_terms"] = tfidf_data["top_matching_terms"]

            # Calculate hybrid score: 0.7 * LLM + 0.3 * TF-IDF
            llm_score = result.get("weighted_score", 0)  # Already a percentage
            tfidf_score = tfidf_data["similarity_percentage"]  # Already a percentage
            hybrid_score = 0.7 * llm_score + 0.3 * tfidf_score
            result["hybrid_score"] = round(hybrid_score, 1)

    # Display hybrid scores
    print(f"\n  Hybrid Scores (0.7 * LLM + 0.3 * TF-IDF):")
    for result in ranked_results:
        name = result.get("name", "Unknown")
        llm = result.get("weighted_score", 0)
        tfidf = result.get("tfidf_similarity", 0) * 100
        hybrid = result.get("hybrid_score", 0)
        print(f"    {name}: LLM={llm:.1f}% | TF-IDF={tfidf:.1f}% | Hybrid={hybrid:.1f}%")

    # ========================================================================
    # STAGE 6: Generate Visualizations
    # ========================================================================
    print()
    print_separator()
    print("  STAGE 6: Generating Visualizations (Charts)")
    print_separator()

    # Initialize the visualizer
    visualizer = ResultVisualizer()

    # Generate all charts (bar + radar)
    chart_paths = visualizer.generate_all_charts(ranked_results, output_dir="./output")

    # ========================================================================
    # STAGE 7: LLM Comparison Analysis
    # ========================================================================
    if not args.no_comparative:
        print()
        print_separator()
        print("  STAGE 7: LLM Comparison Analysis (Gemini vs Llama)")
        print_separator()

        # Initialize the comparator with both engines
        comparator = LLMComparator(gemini_engine, llama_engine)

        # Use the first sample resume text for comparison
        # Read the first resume file for comparison testing
        from utils import read_file_text, clean_text
        if resume_paths:
            sample_text = read_file_text(resume_paths[0])
            if sample_text:
                sample_text = clean_text(sample_text)
                comparison_report = comparator.run_comparison(sample_text)
                comparator.display_report(comparison_report)

    # ========================================================================
    # STAGE 8: Export Results
    # ========================================================================
    print()
    print_separator()
    print("  STAGE 8: Exporting Results")
    print_separator()

    # Determine export format(s)
    export_format = args.export

    # Handle 'both' export option
    if export_format == "both":
        # Export to both JSON and CSV
        json_path = args.output if args.output and args.output.endswith(".json") else "./cv_sorting_results.json"
        csv_path = args.output if args.output and args.output.endswith(".csv") else "./cv_sorting_results.csv"

        ranker.export_results(ranked_results, "json", json_path)
        ranker.export_results(ranked_results, "csv", csv_path)
    else:
        # Export to single format
        output_path = args.output or f"./cv_sorting_results.{export_format}"
        ranker.export_results(ranked_results, export_format, output_path)

    # ========================================================================
    # STAGE 9: Generate Report PDF
    # ========================================================================
    print()
    print_separator()
    print("  STAGE 9: Generating Report PDF (3 pages)")
    print_separator()

    # Initialize the report generator
    report_gen = ReportGenerator()

    # Generate the 3-page PDF report in the Report/ directory
    report_path = report_gen.generate_report(
        ranked_results=ranked_results,
        job_data=parsed_job,
        output_path="../Report/report.pdf"  # Report/ directory at project root
    )

    # ========================================================================
    # Pipeline Complete - Show Summary
    # ========================================================================
    total_time = time.time() - pipeline_start

    display_pipeline_summary(
        resume_count=len(resume_paths),
        parsed_count=len(parsed_resumes),
        matched_count=len(match_results),
        total_time=total_time,
        gemini_stats=gemini_engine.get_stats(),
        llama_stats=llama_engine.get_stats(),
    )

    # Return success exit code
    return 0


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================
# This block executes when the script is run directly: python main.py [args]
# It does NOT execute when the file is imported as a module.

if __name__ == "__main__":
    """
    Main entry point for the CV Sorting pipeline.

    Execution flow:
    1. Create argument parser with all CLI options
    2. Parse command-line arguments
    3. Run the pipeline with parsed arguments
    4. Exit with appropriate code (0=success, 1=error)

    Usage Examples:
        # Basic usage:
        python main.py --resumes ./resumes/ --job ./jd.txt \\
                       --gemini-key AIza_xxx --groq-key gsk_xxx

        # With environment variables:
        export GEMINI_API_KEY=AIza_xxx
        export GROQ_API_KEY=gsk_xxx
        python main.py --resumes ./resumes/ --job ./jd.txt

        # With all options:
        python main.py --resumes ./resumes/ --job ./jd.txt \\
                       --gemini-key AIza_xxx --groq-key gsk_xxx \\
                       --export both --output ./results/ranking \\
                       --no-details --no-comparative
    """
    # Step 1: Create the argument parser
    # This defines all the CLI arguments the program accepts
    arg_parser = create_argument_parser()

    # Step 2: Parse the command-line arguments
    # sys.argv[1:] contains all arguments after the script name
    # argparse automatically handles --help, errors, and type conversion
    args = arg_parser.parse_args()

    # Step 3: Run the main pipeline with the parsed arguments
    # run_pipeline returns 0 for success, 1 for error
    try:
        exit_code = run_pipeline(args)
    except KeyboardInterrupt:
        # Handle Ctrl+C gracefully
        print("\n\n  Pipeline interrupted by user (Ctrl+C). Exiting...")
        exit_code = 1
    except Exception as e:
        # Catch any unhandled exceptions
        print(f"\n\n  FATAL ERROR: {str(e)}")
        logger.error(f"Unhandled exception: {str(e)}", exc_info=True)
        exit_code = 1

    # Step 4: Exit with the appropriate code
    # Code 0 = success (pipeline completed without errors)
    # Code 1 = failure (an error occurred during execution)
    sys.exit(exit_code)
