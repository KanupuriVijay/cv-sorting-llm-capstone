"""
visualizer.py - Data Visualization Module for CV Sorting using LLMs
====================================================================
This module generates visual charts to present candidate ranking results:

    1. Bar Chart - Overall weighted scores for all candidates (comparison view)
    2. Radar/Spider Charts - Per-candidate dimension breakdown (6 dimensions)

Why Visualizations Matter for CV Sorting:
    - Recruiters can instantly see score differences at a glance
    - Radar charts reveal each candidate's strength/weakness profile
    - Visual output is more impactful in reports and presentations
    - Charts complement the numerical scores from matcher.py

Technical Implementation:
    - Uses matplotlib (industry-standard Python plotting library)
    - Saves charts as PNG files in the output/ directory
    - Color-coded by recommendation: green (STRONG_FIT), blue (GOOD_FIT),
      orange (MODERATE_FIT), red (WEAK_FIT/NOT_RECOMMENDED)

Example Usage:
    >>> from visualizer import ResultVisualizer
    >>> viz = ResultVisualizer()
    >>> viz.generate_bar_chart(ranked_results, output_dir="./output")
    >>> viz.generate_radar_charts(ranked_results, output_dir="./output")

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# IMPORTS
# ============================================================================

import os        # Operating system interface for directory operations
import numpy as np  # NumPy for numerical operations (angles for radar chart)
from typing import Dict, List, Any, Optional  # Type hints
import matplotlib  # matplotlib base for backend configuration
matplotlib.use('Agg')  # Use non-interactive Agg backend (no GUI needed for PNG output)
import matplotlib.pyplot as plt  # Plotting interface for creating charts
import matplotlib.patches as mpatches  # For legend patches

# Import configuration for scoring labels
from config import SCORING_LABELS, SCORING_WEIGHTS

# Import utility functions for logging
from utils import setup_logger

# Create a module-level logger for visualization operations
logger = setup_logger("visualizer")


# ============================================================================
# CLASS: ResultVisualizer
# ============================================================================
class ResultVisualizer:
    """
    Generates visual charts for candidate ranking results.

    Creates matplotlib-based PNG charts:
    1. Horizontal bar chart comparing all candidates' overall scores
    2. Radar/spider charts showing per-dimension scores for each candidate

    Attributes:
        color_map (Dict): Maps recommendation strings to colors.
        dimension_labels (List): Labels for the 6 scoring dimensions.

    Example:
        >>> viz = ResultVisualizer()
        >>> viz.generate_bar_chart(ranked_results, "./output")
        >>> viz.generate_radar_charts(ranked_results, "./output")
    """

    def __init__(self):
        """
        Initialize the visualizer with color mappings and dimension labels.

        Color mapping for recommendation levels:
        - STRONG_FIT: Green (#2ecc71) - Clearly qualified
        - GOOD_FIT: Blue (#3498db) - Well qualified
        - MODERATE_FIT: Orange (#f39c12) - Partially qualified
        - WEAK_FIT: Red (#e74c3c) - Significant gaps
        - NOT_RECOMMENDED: Dark Red (#c0392b) - Not suitable

        Example:
            >>> viz = ResultVisualizer()
        """
        # Color mapping: recommendation -> hex color code
        # Example: "STRONG_FIT" -> green (#2ecc71) for positive visual signal
        self.color_map = {
            "STRONG_FIT": "#2ecc71",       # Green - excellent match
            "GOOD_FIT": "#3498db",         # Blue - good match
            "MODERATE_FIT": "#f39c12",     # Orange - moderate match
            "WEAK_FIT": "#e74c3c",         # Red - weak match
            "NOT_RECOMMENDED": "#c0392b",  # Dark red - poor match
        }

        # Default color for unknown recommendations
        self.default_color = "#95a5a6"  # Gray

        # Dimension labels for radar charts (matching config.SCORING_LABELS)
        # These are the 6 axes of the radar/spider chart
        self.dimension_labels = [
            "Skills",          # Technical Skills Match
            "Experience",      # Experience Relevance
            "Education",       # Education Alignment
            "Domain",          # Domain Knowledge
            "Certifications",  # Certifications & Training
            "Soft Skills",     # Soft Skills & Leadership
        ]

        # Dimension keys matching the labels (for accessing score dicts)
        self.dimension_keys = [
            "skills", "experience", "education",
            "domain_knowledge", "certifications", "soft_skills"
        ]

        # Log initialization
        logger.info("ResultVisualizer initialized")

    def _get_color(self, recommendation: str) -> str:
        """
        Get the color code for a recommendation level.

        Args:
            recommendation (str): Recommendation string (e.g., "STRONG_FIT").

        Returns:
            str: Hex color code (e.g., "#2ecc71").

        Example:
            >>> color = viz._get_color("STRONG_FIT")
            >>> print(color)  # "#2ecc71" (green)
        """
        return self.color_map.get(recommendation, self.default_color)

    def _ensure_output_dir(self, output_dir: str) -> None:
        """
        Create the output directory if it doesn't exist.

        Args:
            output_dir (str): Path to the output directory.

        Example:
            >>> viz._ensure_output_dir("./output")  # Creates ./output/ if needed
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            logger.info(f"Created output directory: {output_dir}")

    def generate_bar_chart(
        self,
        ranked_results: List[Dict[str, Any]],
        output_dir: str = "./output"
    ) -> Optional[str]:
        """
        Generate a horizontal bar chart comparing all candidates' overall scores.

        Creates a color-coded bar chart where:
        - Each bar represents a candidate's weighted score (%)
        - Bar color indicates recommendation level (green/blue/orange/red)
        - Candidates are sorted by score (best at top)
        - Score values are displayed on each bar

        Args:
            ranked_results (List[Dict]): List of ranked candidate results.
            output_dir (str): Directory to save the chart PNG. Default: "./output"

        Returns:
            Optional[str]: Path to the saved PNG file, or None if failed.

        Example:
            >>> path = viz.generate_bar_chart(results, "./output")
            >>> print(path)  # "./output/candidate_ranking_bar_chart.png"
        """
        try:
            # Ensure the output directory exists
            self._ensure_output_dir(output_dir)

            # Extract data for the chart
            # Reverse the list so best candidate is at the top of the horizontal bar chart
            names = [r.get("name", "Unknown") for r in reversed(ranked_results)]
            scores = [r.get("weighted_score", 0) for r in reversed(ranked_results)]
            recommendations = [r.get("recommendation", "N/A") for r in reversed(ranked_results)]
            colors = [self._get_color(rec) for rec in recommendations]

            # Create the figure and axis
            # figsize: (width, height) in inches
            fig, ax = plt.subplots(figsize=(12, max(4, len(names) * 0.8)))

            # Create horizontal bar chart
            # barh = horizontal bars (easier to read candidate names)
            bars = ax.barh(range(len(names)), scores, color=colors, edgecolor='white', height=0.6)

            # Add score values on each bar
            for i, (bar, score) in enumerate(zip(bars, scores)):
                # Place text at the end of each bar
                ax.text(
                    bar.get_width() + 0.5,  # x position (slightly after bar end)
                    bar.get_y() + bar.get_height() / 2,  # y position (center of bar)
                    f'{score:.1f}%',  # Score text with 1 decimal
                    va='center',       # Vertical alignment
                    fontsize=10,       # Font size
                    fontweight='bold', # Bold for emphasis
                )

            # Set axis labels and title
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names, fontsize=11)
            ax.set_xlabel('Weighted Score (%)', fontsize=12, fontweight='bold')
            ax.set_title(
                'Candidate Ranking - Overall Weighted Scores\n'
                '(LLM: Llama 3.3 70B via Groq | Parsing: Gemini 2.5 Flash)',
                fontsize=14, fontweight='bold', pad=15
            )

            # Set x-axis limits (0 to 110 to leave room for score labels)
            ax.set_xlim(0, 110)

            # Add grid lines for readability
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)  # Grid behind bars

            # Add a legend for recommendation colors
            legend_patches = [
                mpatches.Patch(color=self.color_map["STRONG_FIT"], label="Strong Fit"),
                mpatches.Patch(color=self.color_map["GOOD_FIT"], label="Good Fit"),
                mpatches.Patch(color=self.color_map["MODERATE_FIT"], label="Moderate Fit"),
                mpatches.Patch(color=self.color_map["WEAK_FIT"], label="Weak Fit"),
            ]
            ax.legend(handles=legend_patches, loc='lower right', fontsize=9)

            # Adjust layout to prevent label clipping
            plt.tight_layout()

            # Save the chart as PNG
            output_path = os.path.join(output_dir, "candidate_ranking_bar_chart.png")
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(fig)  # Close the figure to free memory

            # Log success
            logger.info(f"Bar chart saved to: {output_path}")
            print(f"  ✓ Bar chart saved: {output_path}")

            return output_path

        except Exception as e:
            logger.error(f"Failed to generate bar chart: {str(e)}")
            print(f"  ✗ Bar chart generation failed: {str(e)}")
            return None

    def generate_radar_charts(
        self,
        ranked_results: List[Dict[str, Any]],
        output_dir: str = "./output",
        max_candidates: int = 5
    ) -> Optional[str]:
        """
        Generate radar/spider charts showing dimension-wise scores per candidate.

        Creates a single figure with one radar chart per candidate (up to
        max_candidates). Each radar chart has 6 axes representing the scoring
        dimensions, with the filled area showing the candidate's scores.

        Args:
            ranked_results (List[Dict]): List of ranked candidate results.
            output_dir (str): Directory to save the chart PNG.
            max_candidates (int): Max number of candidates to show. Default: 5.

        Returns:
            Optional[str]: Path to saved PNG, or None if failed.

        Example:
            >>> path = viz.generate_radar_charts(results, "./output", max_candidates=5)
            >>> print(path)  # "./output/candidate_radar_charts.png"
        """
        try:
            # Ensure output directory exists
            self._ensure_output_dir(output_dir)

            # Limit to top N candidates
            candidates = ranked_results[:max_candidates]
            num_candidates = len(candidates)

            if num_candidates == 0:
                logger.warning("No candidates to generate radar charts for")
                return None

            # Number of dimensions for the radar chart
            num_dims = len(self.dimension_labels)

            # Calculate angles for each dimension axis
            # np.linspace creates evenly spaced angles around the circle
            angles = np.linspace(0, 2 * np.pi, num_dims, endpoint=False).tolist()
            angles += angles[:1]  # Close the polygon by repeating first angle

            # Create subplot grid (arrange radar charts in a row)
            fig, axes = plt.subplots(
                1, num_candidates,
                figsize=(5 * num_candidates, 5),
                subplot_kw=dict(polar=True)  # Polar coordinate system for radar
            )

            # Handle single candidate case (axes is not a list)
            if num_candidates == 1:
                axes = [axes]

            # Generate radar chart for each candidate
            for idx, (candidate, ax) in enumerate(zip(candidates, axes)):
                # Get scores for each dimension
                scores_dict = candidate.get("scores", {})
                scores = [scores_dict.get(key, 0) for key in self.dimension_keys]
                scores += scores[:1]  # Close the polygon

                # Get color based on recommendation
                color = self._get_color(candidate.get("recommendation", "N/A"))

                # Draw the filled radar polygon
                ax.fill(angles, scores, color=color, alpha=0.25)

                # Draw the outline
                ax.plot(angles, scores, color=color, linewidth=2, linestyle='solid')

                # Draw score dots at each vertex
                ax.scatter(angles[:-1], scores[:-1], color=color, s=50, zorder=5)

                # Set dimension labels at each axis
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(self.dimension_labels, fontsize=8)

                # Set radial limits (0 to 10)
                ax.set_ylim(0, 10)
                ax.set_yticks([2, 4, 6, 8, 10])
                ax.set_yticklabels(['2', '4', '6', '8', '10'], fontsize=7, alpha=0.7)

                # Set title for this candidate's radar chart
                name = candidate.get("name", "Unknown")
                weighted = candidate.get("weighted_score", 0)
                rec = candidate.get("recommendation", "N/A")
                ax.set_title(
                    f"#{idx + 1} {name}\n{weighted:.1f}% ({rec})",
                    fontsize=10, fontweight='bold', pad=20
                )

            # Add a main title
            fig.suptitle(
                'Candidate Dimension Analysis - Radar Charts\n'
                '(6 Dimensions | Scored 0-10 | LLM: Llama 3.3 70B via Groq)',
                fontsize=13, fontweight='bold', y=1.02
            )

            # Adjust layout
            plt.tight_layout()

            # Save the chart
            output_path = os.path.join(output_dir, "candidate_radar_charts.png")
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(fig)

            # Log success
            logger.info(f"Radar charts saved to: {output_path}")
            print(f"  ✓ Radar charts saved: {output_path}")

            return output_path

        except Exception as e:
            logger.error(f"Failed to generate radar charts: {str(e)}")
            print(f"  ✗ Radar chart generation failed: {str(e)}")
            return None

    def generate_all_charts(
        self,
        ranked_results: List[Dict[str, Any]],
        output_dir: str = "./output"
    ) -> Dict[str, Optional[str]]:
        """
        Generate all visualization charts (bar + radar) for the ranking results.

        Convenience method that calls both generate_bar_chart and
        generate_radar_charts and returns paths to all generated files.

        Args:
            ranked_results (List[Dict]): Ranked candidate results.
            output_dir (str): Output directory for chart PNGs.

        Returns:
            Dict with keys "bar_chart" and "radar_charts", values are file paths.

        Example:
            >>> paths = viz.generate_all_charts(results, "./output")
            >>> print(paths["bar_chart"])    # "./output/candidate_ranking_bar_chart.png"
            >>> print(paths["radar_charts"]) # "./output/candidate_radar_charts.png"
        """
        logger.info("Generating all visualization charts...")
        print("\n  Generating Visualizations:")

        # Generate bar chart
        bar_path = self.generate_bar_chart(ranked_results, output_dir)

        # Generate radar charts
        radar_path = self.generate_radar_charts(ranked_results, output_dir)

        # Return paths
        return {
            "bar_chart": bar_path,
            "radar_charts": radar_path,
        }
