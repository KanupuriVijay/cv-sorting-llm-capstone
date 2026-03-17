"""
ranker.py - Candidate Ranking and Results Module for CV Sorting using LLMs
===========================================================================
This module handles the final ranking stage of the CV sorting pipeline:
    1. Aggregates match scores from all candidates
    2. Sorts candidates by weighted score (descending = best first)
    3. Generates a comparative ranking using LLM (Llama 3.3 70B via Groq)
    4. Produces detailed terminal output with visual indicators
    5. Exports results to JSON and CSV formats

The ranker takes match results from the CandidateJobMatcher and produces
the final ranked list with detailed per-candidate feedback.

Output Formats:
    1. Terminal display: Rich formatted output with score bars and explanations
    2. JSON export: Machine-readable complete results file
    3. CSV export: Spreadsheet-compatible summary for recruiters

Example:
    >>> ranker = CandidateRanker(llama_engine=llama)
    >>> ranked = ranker.rank_candidates(match_results, job_data)
    >>> ranker.display_results(ranked, job_data)
    >>> ranker.export_results(ranked, "json", "./output/rankings.json")

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# IMPORTS
# ============================================================================

import json       # JSON encoding for export and prompt construction
import time       # Time utilities for performance measurement
from typing import Optional, Dict, List, Any  # Type hints for function signatures

# Import configuration: scoring labels, weights, output settings, prompt templates
from config import SCORING_LABELS, SCORING_WEIGHTS, OUTPUT_CONFIG, PROMPTS

# Import utility functions for display, export, and logging
from utils import (
    setup_logger,           # Create a named logger for this module
    format_score,           # Format scores with visual bars
    print_header,           # Print formatted section headers
    print_separator,        # Print horizontal separator lines
    export_results_json,    # Export results to JSON file
    export_results_csv,     # Export results to CSV file
    safe_json_parse,        # Parse JSON with fallback strategies
    truncate_text,          # Truncate long text for logging
)

# Import the LLM engine base class for type hints
from llm_engine import LLMEngine  # Abstract base class for LLM engines

# Create a module-level logger for ranking operations
logger = setup_logger("ranker")


# ============================================================================
# CLASS: CandidateRanker
# ============================================================================
class CandidateRanker:
    """
    Ranks candidates based on match scores and generates detailed output.

    This class takes match results from CandidateJobMatcher and:
    1. Sorts candidates by weighted score
    2. Assigns ranks (1 = best fit)
    3. Optionally generates comparative ranking via LLM
    4. Displays rich formatted results in the terminal
    5. Exports results to JSON/CSV

    Attributes:
        llm_engine (LLMEngine): Llama 3.3 70B engine for comparative analysis.
        ranked_results (List): Most recently ranked results.

    Example:
        >>> ranker = CandidateRanker(llama_engine=llama)
        >>> ranked = ranker.rank_candidates(match_results, job_data)
        >>> ranker.display_results(ranked, job_data)
        >>> ranker.export_results(ranked, "json", "./output/rankings.json")
    """

    def __init__(self, llama_engine: Optional[LLMEngine] = None):
        """
        Initialize the ranker with an optional Llama 3.3 70B engine.

        Args:
            llama_engine (Optional[LLMEngine]): Llama 3.3 70B engine for comparative
                                                  ranking analysis. If None,
                                                  comparative analysis is skipped.

        Example:
            >>> llama = create_engine("groq_llama", api_key="gsk_xxx")
            >>> ranker = CandidateRanker(llama_engine=llama)
        """
        # Store the Llama engine for comparative ranking
        # Can be None if comparative analysis is not needed
        self.llm_engine = llama_engine

        # Store the most recent ranked results
        self.ranked_results = []

        # Log initialization
        if llama_engine:
            logger.info(f"CandidateRanker initialized with {llama_engine.__class__.__name__}")
        else:
            logger.info("CandidateRanker initialized (no LLM for comparative ranking)")

    def rank_candidates(
        self,
        match_results: List[Dict[str, Any]],
        job_data: Dict[str, Any],
        use_comparative: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Sort and rank candidates by their weighted match scores.

        Takes the list of match results from CandidateJobMatcher, sorts them
        by weighted_score in descending order (highest = best), assigns rank
        numbers, and optionally generates a comparative LLM analysis.

        Args:
            match_results (List[Dict]): List of match results from CandidateJobMatcher.
                                        Each dict has: name, scores, weighted_score, etc.
            job_data (Dict): Parsed job description for context.
            use_comparative (bool): Whether to generate LLM comparative analysis.
                                     Default: True. Set to False to skip for speed.

        Returns:
            List[Dict[str, Any]]: Ranked list of candidates (best first).
                                   Each dict has an added "rank" field (1 = best).

        Example:
            >>> match_results = [
            ...     {"name": "Alice", "weighted_score": 85.2, ...},
            ...     {"name": "Bob", "weighted_score": 72.1, ...},
            ...     {"name": "Charlie", "weighted_score": 61.8, ...},
            ... ]
            >>> ranked = ranker.rank_candidates(match_results, job_data)
            >>> for r in ranked:
            ...     print(f"Rank {r['rank']}: {r['name']} ({r['weighted_score']}%)")
            # "Rank 1: Alice (85.2%)"
            # "Rank 2: Bob (72.1%)"
            # "Rank 3: Charlie (61.8%)"
        """
        # Log the ranking operation
        logger.info(f"Ranking {len(match_results)} candidates...")

        # ---- STEP 1: Sort by weighted score (descending) ----
        # sorted() with key=lambda extracts the weighted_score for comparison
        # reverse=True puts the highest score first (Rank 1 = best candidate)
        sorted_results = sorted(
            match_results,
            key=lambda x: x.get("weighted_score", 0),  # Sort key: weighted_score
            reverse=True  # Descending order: highest score = Rank 1
        )

        # ---- STEP 2: Assign rank numbers ----
        # enumerate with start=1 gives us 1-based rank numbers
        for rank, result in enumerate(sorted_results, start=1):
            # Add the rank field to each result dictionary
            result["rank"] = rank

        # ---- STEP 3: Optional comparative LLM analysis ----
        # Use Qwen3 to generate comparative insights about the ranking
        comparative_insights = None
        if use_comparative and self.llm_engine is not None and len(sorted_results) > 1:
            logger.info("Generating comparative ranking analysis via Qwen3...")
            comparative_insights = self._generate_comparative_analysis(
                sorted_results, job_data
            )

        # If comparative insights were generated, add them to results
        if comparative_insights:
            # Merge comparative insights into individual candidate results
            self._merge_comparative_insights(sorted_results, comparative_insights)

        # Store the ranked results for later access
        self.ranked_results = sorted_results

        # Log ranking complete
        logger.info(f"Ranking complete. Top candidate: {sorted_results[0]['name']} "
                     f"({sorted_results[0]['weighted_score']:.1f}%)")

        # Return the ranked list
        return sorted_results

    def _generate_comparative_analysis(
        self,
        ranked_results: List[Dict[str, Any]],
        job_data: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Generate LLM-powered comparative analysis of all ranked candidates.

        Sends a summary of all candidate evaluations to Qwen3 for
        side-by-side comparison and additional insights.

        Args:
            ranked_results (List[Dict]): Sorted candidate results.
            job_data (Dict): Parsed job description.

        Returns:
            Optional[Dict]: Comparative insights from Qwen3, or None.

        Example:
            >>> insights = ranker._generate_comparative_analysis(results, job)
            >>> print(insights["hiring_recommendation"])
            # "Alice is the strongest candidate with exceptional technical skills..."
        """
        try:
            # Build a summary of all candidate evaluations for the prompt
            evaluations_summary = ""

            # Iterate through ranked candidates and build summary text
            for result in ranked_results:
                # Format each candidate's key information
                evaluations_summary += f"\n--- {result['name']} (Rank {result['rank']}) ---\n"
                evaluations_summary += f"Weighted Score: {result['weighted_score']:.1f}%\n"
                evaluations_summary += f"Recommendation: {result['recommendation']}\n"

                # Add per-dimension scores
                evaluations_summary += "Dimension Scores:\n"
                for dim, label in SCORING_LABELS.items():
                    score = result.get("scores", {}).get(dim, 0)
                    evaluations_summary += f"  - {label}: {score}/10\n"

                # Add strengths and gaps
                evaluations_summary += f"Strengths: {', '.join(result.get('strengths', ['N/A']))}\n"
                evaluations_summary += f"Gaps: {', '.join(result.get('gaps', ['None']))}\n"

            # Build the comparative ranking prompt
            # PROMPTS["comparative_ranking"] has {job_title} and {evaluations_summary} placeholders
            comparative_prompt = PROMPTS["comparative_ranking"].format(
                job_title=job_data.get("job_title", "Unknown Position"),
                evaluations_summary=evaluations_summary
            )

            # Call Qwen3 for comparative analysis
            llm_response = self.llm_engine.generate(comparative_prompt)

            # Parse the response
            if llm_response:
                return safe_json_parse(llm_response)

            return None

        except Exception as e:
            # Log error but don't fail the ranking
            logger.warning(f"Comparative analysis failed: {str(e)}")
            return None

    def _merge_comparative_insights(
        self,
        ranked_results: List[Dict[str, Any]],
        insights: Dict[str, Any]
    ) -> None:
        """
        Merge comparative insights from LLM into individual candidate results.

        Takes the comparative analysis response and adds relevant insights
        to each candidate's result dictionary.

        Args:
            ranked_results (List[Dict]): Ranked candidate results to enrich.
            insights (Dict): Comparative insights from Qwen3.

        Returns:
            None (modifies ranked_results in place)

        Example:
            >>> ranker._merge_comparative_insights(results, insights)
            >>> print(results[0].get("comparative_insight"))
            # "Strongest candidate with 5+ years of relevant experience..."
        """
        # Extract the ranked candidates from insights
        insight_candidates = insights.get("ranked_candidates", [])

        # Create a lookup by name for quick matching
        # Example: {"Alice": {"comparative_insight": "...", ...}, ...}
        insight_by_name = {}
        for ic in insight_candidates:
            if isinstance(ic, dict) and "name" in ic:
                insight_by_name[ic["name"]] = ic

        # Merge insights into ranked results
        for result in ranked_results:
            candidate_name = result.get("name", "")

            # Look up this candidate in the insights
            if candidate_name in insight_by_name:
                candidate_insight = insight_by_name[candidate_name]

                # Add comparative insight text
                result["comparative_insight"] = candidate_insight.get(
                    "comparative_insight", ""
                )

                # Add standout factors
                result["standout_factors"] = candidate_insight.get(
                    "standout_factors", []
                )

        # Add overall hiring recommendation to the first (top) candidate
        if ranked_results:
            ranked_results[0]["hiring_recommendation"] = insights.get(
                "hiring_recommendation", ""
            )

    def display_results(
        self,
        ranked_results: List[Dict[str, Any]],
        job_data: Dict[str, Any],
        show_details: bool = True
    ) -> None:
        """
        Display ranked results in a rich formatted terminal output.

        Produces a comprehensive terminal display including:
        - Header with job title
        - Summary table with all candidates
        - Detailed breakdown for each candidate (if show_details=True)
        - Score bars, explanations, strengths, and gaps

        Args:
            ranked_results (List[Dict]): Ranked candidate results to display.
            job_data (Dict): Job description for context.
            show_details (bool): Whether to show per-candidate detail breakdown.
                                  Default: True.

        Returns:
            None (prints directly to stdout)

        Example:
            >>> ranker.display_results(ranked, job_data)
            # ======================================================================
            # >>>  CV SORTING RESULTS  <<<
            # ======================================================================
            # Job: Senior Software Engineer
            # Candidates Evaluated: 5
            # ...
        """
        # Get job title for display
        job_title = job_data.get("job_title", "Unknown Position")

        # ---- Print main header ----
        print()
        print_header("CV SORTING RESULTS - FINAL RANKINGS")

        # ---- Print job information ----
        print(f"\n  Job Title: {job_title}")
        print(f"  Candidates Evaluated: {len(ranked_results)}")
        print(f"  Scoring Dimensions: {len(SCORING_WEIGHTS)}")
        print(f"  Scoring Weights: ", end="")
        weights_str = " | ".join(
            f"{SCORING_LABELS[dim]}: {w*100:.0f}%"
            for dim, w in SCORING_WEIGHTS.items()
        )
        print(weights_str)

        # ---- Print summary ranking table ----
        print()
        print_separator("=")
        print("  RANKING SUMMARY")
        print_separator("=")

        # Table header
        print(f"\n  {'Rank':<6}{'Candidate':<25}{'Score':<12}{'Recommendation':<20}")
        print_separator("-")

        # Print each candidate's summary row
        for result in ranked_results:
            rank = result.get("rank", "?")
            name = result.get("name", "Unknown")[:23]  # Truncate long names
            score = result.get("weighted_score", 0)
            recommendation = result.get("recommendation", "N/A")

            # Add visual indicator based on recommendation
            # Example: "✓ STRONG_FIT" for top candidates
            indicator = self._get_recommendation_indicator(recommendation)

            # Print the summary row
            print(f"  {rank:<6}{name:<25}{score:<12.1f}{indicator} {recommendation}")

        print_separator("-")

        # ---- Print detailed breakdown for each candidate (if requested) ----
        if show_details:
            print()
            print_separator("=")
            print("  DETAILED CANDIDATE EVALUATIONS")
            print_separator("=")

            for result in ranked_results:
                self._display_candidate_detail(result)

        # ---- Print hiring recommendation (if available) ----
        if ranked_results and ranked_results[0].get("hiring_recommendation"):
            print()
            print_separator("=")
            print("  HIRING RECOMMENDATION")
            print_separator("=")
            print(f"\n  {ranked_results[0]['hiring_recommendation']}")
            print()

        # ---- Print footer ----
        print_separator("=")
        print("  End of CV Sorting Results")
        print_separator("=")
        print()

    def _display_candidate_detail(self, result: Dict[str, Any]) -> None:
        """
        Display detailed evaluation for a single candidate.

        Shows per-dimension scores with visual bars, explanations,
        strengths, gaps, and overall summary.

        Args:
            result (Dict): Single candidate's match result.

        Returns:
            None (prints directly to stdout)

        Example:
            >>> ranker._display_candidate_detail(alice_result)
            # ------------------------------------------------------------------
            # Rank #1: Alice Smith | Score: 85.20% | STRONG_FIT
            # ------------------------------------------------------------------
            # Technical Skills Match:     8.00/10.00 [████████░░] 80.0%
            # ...
        """
        # Extract candidate information
        rank = result.get("rank", "?")
        name = result.get("name", "Unknown")
        score = result.get("weighted_score", 0)
        recommendation = result.get("recommendation", "N/A")

        # Print candidate header
        print()
        print_separator("-")
        indicator = self._get_recommendation_indicator(recommendation)
        print(f"  Rank #{rank}: {name} | Score: {score:.2f}% | {indicator} {recommendation}")
        print_separator("-")

        # Print per-dimension scores with visual bars
        scores = result.get("scores", {})
        explanations = result.get("explanations", {})

        print("\n  Dimension Scores:")
        for dimension, weight in SCORING_WEIGHTS.items():
            # Get the label, score, and explanation for this dimension
            label = SCORING_LABELS.get(dimension, dimension)
            dim_score = scores.get(dimension, 0)
            explanation = explanations.get(dimension, "")

            # Format the score with visual bar
            # Example: "7.50/10.00 [███████░░░] 75.0%"
            score_bar = format_score(dim_score)

            # Print dimension line with padded label
            print(f"    {label:<28} {score_bar}  (weight: {weight*100:.0f}%)")

            # Print explanation if available (indented)
            if explanation and OUTPUT_CONFIG.get("show_explanations", True):
                # Wrap long explanations to fit terminal width
                wrapped = truncate_text(explanation, 300)
                print(f"      → {wrapped}")

        # Print strengths
        strengths = result.get("strengths", [])
        if strengths:
            print(f"\n  Key Strengths:")
            for s in strengths:
                print(f"    ✓ {s}")

        # Print gaps
        gaps = result.get("gaps", [])
        if gaps:
            print(f"\n  Key Gaps:")
            for g in gaps:
                print(f"    ✗ {g}")

        # Print overall summary
        summary = result.get("overall_summary", "")
        if summary:
            print(f"\n  Overall: {truncate_text(summary, 400)}")

        # Print comparative insight (if available from LLM analysis)
        comparative = result.get("comparative_insight", "")
        if comparative:
            print(f"\n  Comparative Insight: {truncate_text(comparative, 300)}")

    def _get_recommendation_indicator(self, recommendation: str) -> str:
        """
        Get a visual indicator emoji/symbol for a recommendation level.

        Maps recommendation strings to visual indicators for terminal display.

        Args:
            recommendation (str): Recommendation label.
                                  Example: "STRONG_FIT", "WEAK_FIT"

        Returns:
            str: Visual indicator character.

        Example:
            >>> ranker._get_recommendation_indicator("STRONG_FIT")   # "★"
            >>> ranker._get_recommendation_indicator("GOOD_FIT")     # "●"
            >>> ranker._get_recommendation_indicator("WEAK_FIT")     # "○"
        """
        # Map recommendations to visual indicators
        indicators = {
            "STRONG_FIT": "★",       # Star = exceptional
            "GOOD_FIT": "●",         # Filled circle = strong
            "MODERATE_FIT": "◐",     # Half circle = moderate
            "WEAK_FIT": "○",         # Empty circle = weak
            "NOT_RECOMMENDED": "✗",  # Cross = not recommended
        }

        # Return the indicator for this recommendation, default to "?"
        return indicators.get(recommendation, "?")

    def export_results(
        self,
        ranked_results: List[Dict[str, Any]],
        export_format: str = "json",
        output_path: str = None
    ) -> bool:
        """
        Export ranked results to a file (JSON or CSV format).

        Creates an output file containing the complete ranked results
        with scores, explanations, and recommendations.

        Args:
            ranked_results (List[Dict]): Ranked candidate results to export.
            export_format (str): Output format - "json" or "csv". Default: "json"
            output_path (str): Output file path. If None, auto-generates a name.
                               Example: "./output/rankings.json"

        Returns:
            bool: True if export was successful, False otherwise.

        Example:
            >>> ranker.export_results(ranked, "json", "./rankings.json")
            # Creates rankings.json with full results
            >>> ranker.export_results(ranked, "csv", "./rankings.csv")
            # Creates rankings.csv with summary table
        """
        # Auto-generate output path if not provided
        if output_path is None:
            output_path = f"./cv_sorting_results.{export_format}"

        # Log the export operation
        logger.info(f"Exporting results to {export_format.upper()}: {output_path}")

        # Dispatch to the appropriate export function based on format
        if export_format.lower() == "json":
            # Export to JSON format (full detailed results)
            success = export_results_json(ranked_results, output_path)

        elif export_format.lower() == "csv":
            # Export to CSV format (summary table for spreadsheets)
            success = export_results_csv(ranked_results, output_path)

        else:
            # Unsupported format
            logger.error(f"Unsupported export format: {export_format}. Use 'json' or 'csv'.")
            return False

        # Print export status to terminal
        if success:
            print(f"\n  ✓ Results exported to: {output_path}")
        else:
            print(f"\n  ✗ Failed to export results to: {output_path}")

        return success
