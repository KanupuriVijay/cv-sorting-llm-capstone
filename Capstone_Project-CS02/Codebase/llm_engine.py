"""
llm_engine.py - Dual LLM Engine Abstraction Module for CV Sorting
==================================================================
This module provides a unified interface to interact with TWO different
Large Language Models (LLMs) from DIFFERENT PROVIDERS used in the CV sorting pipeline:

    LLM 1 - Google Gemini 2.5 Flash (by Google DeepMind, via Google AI API):
        - Architecture: Mixture-of-Experts (MoE) Transformer with native JSON mode
        - Task: Resume parsing and Job Description structured extraction
        - Why Gemini 2.5 Flash for Parsing:
          (a) ExtractBench (KDD 2026) ranks it #1 for document→JSON extraction
              with 71% JSON validity rate — highest of 100+ models tested.
          (b) Native JSON response mode (`response_mime_type: "application/json"`)
              guarantees valid JSON output without markdown wrappers.
          (c) MoE architecture activates specialized expert sub-networks for
              different extraction tasks (dates, skills, education), producing
              more accurate extraction with lower latency (~1.6s per resume).
          (d) 1M token context window handles even 10+ page resumes.
        - Free tier: Generous quota for batch processing

    LLM 2 - Llama 3.3 70B Versatile (by Meta, via Groq API):
        - Architecture: Dense Transformer with Grouped Query Attention (GQA)
        - Task: Candidate-job matching, multi-dimensional scoring, and ranking
        - Why Llama 3.3 70B for Matching:
          (a) 70B parameters = deep multi-criteria reasoning about candidate fit
              across 6 weighted scoring dimensions simultaneously.
          (b) GQA architecture = fast inference (~0.8s per call) via Groq LPU.
          (c) Meta's RLHF training excels at analytical/comparative evaluation.
          (d) Different provider (Meta/Groq vs Google) = independent evaluation
              with different training data and biases.
        - Free tier: 30 requests/minute, 14,400 requests/day

Architecture Pattern: Factory + Strategy Pattern
    - LLMEngine is the abstract base providing a common interface
    - GeminiFlashEngine and GroqLlamaEngine are concrete implementations
    - create_engine() is a factory function to instantiate the right engine

Example Usage:
    >>> from llm_engine import create_engine
    >>> gemini = create_engine("gemini_flash", api_key="AIza...")
    >>> response = gemini.generate("Extract skills from: John is a Python developer")
    >>> print(response)  # '{"skills": ["Python"]}'
    >>> llama = create_engine("groq_llama", api_key="gsk_xxx")
    >>> response = llama.generate("Score this candidate match...")
    >>> print(response)  # '{"scores": {"skills": 8, ...}}'

Author: Capstone Project CS[02] - CV Sorting using LLMs
"""

# ============================================================================
# IMPORTS
# ============================================================================

import os        # Operating system interface for environment variables (SSL cert)
import time      # Time utilities for measuring API call duration and rate limiting
import json      # JSON encoding for request bodies sent to LLM APIs
from abc import ABC, abstractmethod  # Abstract Base Class for interface definition
from typing import Optional, Dict, Any  # Type hints for function signatures

# Import configuration constants for model names, parameters, and endpoints
from config import LLM_CONFIG

# Import utility functions for logging and JSON parsing
from utils import setup_logger, safe_json_parse

# Create a module-level logger for this module
# Example: logger.info("Calling Gemini API...") -> "2026-03-15 [INFO] llm_engine: Calling Gemini API..."
logger = setup_logger("llm_engine")


# ============================================================================
# CLASS 1: LLMEngine (Abstract Base Class)
# ============================================================================
class LLMEngine(ABC):
    """
    Abstract base class defining the interface for all LLM engines.

    This class uses the Strategy Pattern to allow interchangeable LLM
    backends. Any new LLM provider (e.g., OpenAI, Anthropic, Cohere)
    can be added by creating a new subclass implementing generate().

    Attributes:
        api_key (str): API authentication key for the LLM provider.
        model_name (str): Name of the specific model to use.
        config (dict): Model-specific configuration (temperature, max_tokens, etc.)

    Example:
        # You don't instantiate LLMEngine directly; use subclasses:
        >>> engine = GeminiFlashEngine(api_key="AIza...")
        >>> engine.generate("Hello, extract data from this text...")
    """

    def __init__(self, api_key: str, model_name: str, config: Dict[str, Any]):
        """
        Initialize the LLM engine with API credentials and configuration.

        Args:
            api_key (str): API key for authentication with the LLM provider.
                           Example: "AIza..." for Gemini, "gsk_abc123..." for Groq
            model_name (str): Name of the model to use.
                              Example: "gemini-2.5-flash", "llama-3.3-70b-versatile"
            config (Dict[str, Any]): Model configuration parameters.
                                     Example: {"temperature": 0.1, "max_tokens": 4096}

        Example:
            >>> engine = GeminiFlashEngine(api_key="AIza...")
            >>> print(engine.model_name)  # "gemini-2.5-flash"
        """
        # Store the API key for authentication in API calls
        self.api_key = api_key

        # Store the model name to specify which model to use in requests
        self.model_name = model_name

        # Store the configuration dict with parameters like temperature, max_tokens
        self.config = config

        # Track total number of API calls made (for monitoring and rate limiting)
        self.call_count = 0

        # Track total time spent on API calls (for performance monitoring)
        self.total_time = 0.0

        # Log the initialization of this engine
        logger.info(f"Initialized {self.__class__.__name__} with model: {model_name}")

    @abstractmethod
    def generate(self, prompt: str) -> Optional[str]:
        """
        Generate a response from the LLM for the given prompt.

        This is the core method that each LLM implementation must provide.
        It sends the prompt to the LLM API and returns the text response.

        Args:
            prompt (str): The input prompt/instruction for the LLM.
                          Example: "Extract skills from this resume: ..."

        Returns:
            Optional[str]: The LLM's text response, or None if the call fails.

        Example:
            >>> response = engine.generate("What are the key skills in this resume?")
            >>> print(response)  # "The key skills are: Python, Java, Machine Learning..."
        """
        # This method must be implemented by each concrete subclass
        pass

    def get_stats(self) -> Dict[str, Any]:
        """
        Get usage statistics for this engine instance.

        Returns metrics about API calls made, total time spent, and average
        call duration. Useful for performance monitoring and cost estimation.

        Returns:
            Dict[str, Any]: Dictionary with call_count, total_time_seconds,
                            and avg_time_seconds.

        Example:
            >>> stats = engine.get_stats()
            >>> print(stats)
            # {"call_count": 5, "total_time_seconds": 12.3, "avg_time_seconds": 2.46}
        """
        # Calculate average time per call (avoid division by zero)
        avg_time = self.total_time / self.call_count if self.call_count > 0 else 0

        # Return a dictionary with all usage statistics
        return {
            "engine": self.__class__.__name__,      # e.g., "GeminiFlashEngine"
            "model": self.model_name,                 # e.g., "gemini-2.5-flash"
            "call_count": self.call_count,            # Total number of API calls
            "total_time_seconds": round(self.total_time, 2),  # Total time in seconds
            "avg_time_seconds": round(avg_time, 2),   # Average time per call
        }


# ============================================================================
# CLASS 2: GeminiFlashEngine (Google Gemini 2.5 Flash via Google AI API) - LLM 1
# ============================================================================
class GeminiFlashEngine(LLMEngine):
    """
    Google AI API engine for Gemini 2.5 Flash model (by Google DeepMind).

    Architecture: Mixture-of-Experts (MoE) Transformer with native JSON mode
    Gemini 2.5 Flash is specifically chosen for resume/JD PARSING because:
    1. ExtractBench (KDD 2026) ranks it #1 for document→JSON extraction
       with 71% JSON validity rate — highest of 100+ models tested
    2. Native JSON response mode (`response_mime_type: "application/json"`)
       guarantees valid JSON output at the API level — no markdown wrappers
    3. MoE architecture activates specialized expert sub-networks, producing
       more accurate extraction with lower latency (~1.6s per resume)
    4. 1M token context window handles even 10+ page resumes without truncation
    5. NOT used for matching because MoE activates only a fraction of params
       per token — less reasoning depth than Llama's full 70B dense network

    API: Google AI Python SDK (google-genai)
    Authentication: API key passed to genai.Client()

    Example:
        >>> gemini = GeminiFlashEngine(api_key="AIza...")
        >>> result = gemini.generate("Parse this resume and extract skills...")
        >>> parsed = json.loads(result)
        >>> print(parsed["skills"])  # ["Python", "Machine Learning", "SQL"]
    """

    def __init__(self, api_key: str):
        """
        Initialize the Gemini Flash engine with API key and Gemini config.

        Sets SSL_CERT_FILE environment variable for corporate proxy compatibility
        before creating the Google GenAI client.

        Args:
            api_key (str): Google AI API key starting with "AIza".
                           Get one free at: https://aistudio.google.com/apikey

        Example:
            >>> gemini = GeminiFlashEngine(api_key="AIzaSyAV11NK6...")
        """
        # Get Gemini-specific configuration from our config module
        # Includes: model_name, max_tokens, temperature, etc.
        gemini_config = LLM_CONFIG["gemini_flash"]

        # Call parent class __init__ to set up common attributes
        # Passes: api_key, model_name from config, and full config dict
        super().__init__(
            api_key=api_key,
            model_name=gemini_config["model_name"],  # "gemini-2.5-flash"
            config=gemini_config                       # Full config
        )

        # Initialize the Google GenAI client using the google-genai SDK
        # This SDK is the modern replacement for the deprecated google-generativeai
        try:
            # Set SSL certificate file for corporate proxy compatibility
            # Walmart corporate network uses a self-signed certificate;
            # Python's default cert bundle doesn't trust it, causing SSL errors.
            # /etc/ssl/cert.pem contains the system's trusted certificate chain.
            # Example error without this: "SSL: CERTIFICATE_VERIFY_FAILED"
            os.environ['SSL_CERT_FILE'] = '/etc/ssl/cert.pem'

            # Import the Google GenAI client library (modern SDK)
            # from google import genai -> genai.Client(api_key=...) pattern
            from google import genai

            # Create a GenAI client instance with our API key
            # This client handles HTTP requests, retries, and response parsing
            self.client = genai.Client(api_key=api_key)

            # Log successful client initialization
            logger.info(f"Gemini Flash client initialized (model: {self.model_name})")

        except ImportError:
            # If the google-genai package is not installed, log an error
            logger.error("google-genai package not installed. Run: pip install google-genai")
            self.client = None

        except Exception as e:
            # Catch any other initialization errors (e.g., invalid API key format)
            logger.error(f"Failed to initialize Gemini Flash client: {str(e)}")
            self.client = None

    def generate(self, prompt: str) -> Optional[str]:
        """
        Send a prompt to Google's Gemini 2.5 Flash model and return the response.

        Uses Gemini's native JSON response mode via `response_mime_type` parameter
        to guarantee valid JSON output. The system instruction is optimized for
        structured data extraction tasks.

        Includes automatic retry with exponential backoff for rate limits (HTTP 429).
        Free tier allows 20 requests/minute — retries wait progressively longer:
            Attempt 1: immediate
            Attempt 2: wait 60s  (rate limit window resets)
            Attempt 3: wait 120s (double the wait)
            Attempt 4: wait 180s (triple the wait)

        Args:
            prompt (str): The prompt to send to the LLM.
                          Example: "Extract JSON from this resume text: ..."

        Returns:
            Optional[str]: The model's response text (guaranteed valid JSON),
                           or None if the call fails after all retries.

        Example:
            >>> response = gemini.generate("List the skills in this resume: ...")
            >>> print(response)  # '{"skills": ["Python", "Java", "SQL"]}'
        """
        # Check if the client was successfully initialized
        if self.client is None:
            logger.error("Gemini Flash client not initialized. Cannot make API call.")
            return None

        # Import types for configuration objects (needed for GenerateContentConfig)
        from google.genai import types

        # Retry configuration for handling rate limits (HTTP 429)
        # Free tier has 20 requests/minute limit; retries wait for the window to reset
        max_retries = 4          # Total attempts before giving up
        base_wait_seconds = 60   # Initial wait time on rate limit (matches ~1 min window)

        # Attempt the API call with retries
        for attempt in range(1, max_retries + 1):
            try:
                # Record the start time to measure API call duration
                start_time = time.time()

                # Log the API call (include attempt number if retrying)
                if attempt == 1:
                    logger.info(f"Calling Google AI API [Gemini 2.5 Flash] "
                                f"(model: {self.model_name})...")
                else:
                    logger.info(f"Calling Google AI API [Gemini 2.5 Flash] "
                                f"(model: {self.model_name}) [Retry {attempt}/{max_retries}]...")
                logger.debug(f"Prompt length: {len(prompt)} characters")

                # Make the API call using Google GenAI SDK's generate_content method
                # Key feature: response_mime_type="application/json" forces valid JSON output
                response = self.client.models.generate_content(
                    model=self.model_name,  # "gemini-2.5-flash"
                    contents=prompt,         # The extraction prompt with resume/JD text
                    config=types.GenerateContentConfig(
                        # System instruction optimized for extraction tasks
                        system_instruction=(
                            "You are a precise data extraction assistant. "
                            "Always respond with valid JSON only. "
                            "Do not include any text outside the JSON object."
                        ),
                        temperature=self.config["temperature"],  # 0.1 for deterministic
                        max_output_tokens=self.config["max_tokens"],  # 4096 tokens
                        # Native JSON mode: Gemini guarantees valid JSON at the API level
                        # This eliminates markdown wrappers and extraneous text
                        response_mime_type="application/json",
                    ),
                )

                # Extract the response text from Gemini's response object
                result_text = response.text

                # Calculate elapsed time and update stats
                elapsed = time.time() - start_time
                self.call_count += 1
                self.total_time += elapsed

                # Log successful call with timing and response length
                logger.info(f"Gemini Flash call completed in {elapsed:.2f}s "
                            f"(response: {len(result_text)} chars)")

                return result_text

            except Exception as e:
                error_str = str(e)

                # Check if error is retryable: rate limit (429) or server overload (503)
                # Example 429: "429 RESOURCE_EXHAUSTED. {'error': ...}"
                # Example 503: "503 UNAVAILABLE. {'error': ...high demand...}"
                is_rate_limit = "429" in error_str or "RESOURCE_EXHAUSTED" in error_str
                is_server_overload = "503" in error_str or "UNAVAILABLE" in error_str
                is_retryable = is_rate_limit or is_server_overload

                if is_retryable and attempt < max_retries:
                    # For 503 server overload, use shorter wait (10s)
                    # For 429 rate limit, use longer wait (60s base)
                    if is_server_overload:
                        wait_time = 10 * attempt  # 10s, 20s, 30s for 503
                    else:
                        wait_time = base_wait_seconds * attempt  # 60s, 120s, 180s for 429

                    # Try to extract the retry delay from the error message
                    # Example: "Please retry in 52.815256757s"
                    import re
                    retry_match = re.search(r'retry in (\d+(?:\.\d+)?)s', error_str)
                    if retry_match:
                        # Use the server-suggested retry delay + 5s buffer
                        wait_time = int(float(retry_match.group(1))) + 5

                    error_type = "Server overload (503)" if is_server_overload else "Rate limit (429)"
                    logger.warning(
                        f"Gemini {error_type} (attempt {attempt}/{max_retries}). "
                        f"Waiting {wait_time}s before retry..."
                    )
                    print(f"  ⏳ Gemini {error_type}. Waiting {wait_time}s "
                          f"before retry (attempt {attempt}/{max_retries})...")

                    # Wait before retrying
                    time.sleep(wait_time)
                else:
                    # Either not a retryable error, or out of retries
                    logger.error(f"Gemini Flash API call failed: {error_str}")
                    return None

        # Should not reach here, but return None as safety
        return None


# ============================================================================
# CLASS 3: GroqLlamaEngine (Llama 3.3 70B via Groq API) - LLM 2
# ============================================================================
class GroqLlamaEngine(LLMEngine):
    """
    Groq API engine for Llama 3.3 70B model (by Meta).

    Architecture: Dense Transformer with Grouped Query Attention (GQA)
    Llama 3.3 70B is specifically chosen for candidate-job MATCHING because:
    1. 70B parameters = deep multi-criteria reasoning about whether candidates
       meet complex job requirements across 6 weighted scoring dimensions
    2. GQA architecture = fast inference (~0.8s per call) via Groq's LPU
       hardware — fast enough for batch matching 5-100 candidates
    3. Meta's RLHF training excels at analytical and comparative evaluation,
       producing detailed, justified explanations for each score assigned
    4. Different provider (Meta/Groq vs Google) = different training data,
       RLHF processes, and biases — genuinely independent evaluation
    5. NOT used for parsing because it lacks native JSON mode — output
       sometimes includes markdown wrappers requiring extra parsing logic

    API Endpoint: https://api.groq.com/openai/v1/chat/completions
    Authentication: Bearer token in Authorization header

    Example:
        >>> llama = GroqLlamaEngine(api_key="gsk_abc123...")
        >>> result = llama.generate("Score this candidate's fit for the role...")
        >>> parsed = json.loads(result)
        >>> print(parsed["scores"]["skills"])  # 8
    """

    def __init__(self, api_key: str):
        """
        Initialize the Groq Llama engine with API key and Llama 3.3 config.

        Args:
            api_key (str): Groq API key starting with "gsk_".
                           Get one free at: https://console.groq.com/keys

        Example:
            >>> llama = GroqLlamaEngine(api_key="gsk_abc123def456...")
        """
        # Get Llama-specific configuration from our config module
        # Includes: model_name, api_base_url, max_tokens, temperature, etc.
        llama_config = LLM_CONFIG["groq_llama"]

        # Call parent class __init__ to set up common attributes
        # Passes: api_key, model_name from config, and full config dict
        super().__init__(
            api_key=api_key,
            model_name=llama_config["model_name"],  # "llama-3.3-70b-versatile"
            config=llama_config                       # Full config
        )

        # Store the base URL for Groq's OpenAI-compatible API
        # Example: "https://api.groq.com/openai/v1"
        self.api_base_url = llama_config["api_base_url"]

        # Initialize the Groq client using the groq Python SDK
        # The SDK handles HTTP requests, retries, and error handling
        try:
            # Import the Groq client library
            from groq import Groq

            # Create a Groq client instance with our API key
            # This client will be used for all subsequent API calls
            self.client = Groq(api_key=api_key)

            # Log successful client initialization
            logger.info(f"Groq Llama client initialized (model: {self.model_name})")

        except ImportError:
            # If the groq package is not installed, log an error
            logger.error("groq package not installed. Run: pip install groq")
            self.client = None

        except Exception as e:
            # Catch any other initialization errors
            logger.error(f"Failed to initialize Groq Llama client: {str(e)}")
            self.client = None

    def generate(self, prompt: str) -> Optional[str]:
        """
        Send a prompt to Groq's Llama 3.3 70B model and return the response.

        Makes an API call to Groq's chat completions endpoint using the
        OpenAI-compatible message format. Uses a system message optimized
        for analytical evaluation and scoring tasks.

        Includes automatic retry with exponential backoff for rate limits (HTTP 429).
        Groq free tier allows 30 requests/min and 100K tokens/day — retries wait
        for the rate limit window to reset before retrying.

        Args:
            prompt (str): The prompt to send to the LLM.
                          Example: "Score this candidate's match against job requirements..."

        Returns:
            Optional[str]: The model's response text, or None if all retries fail.

        Example:
            >>> response = llama.generate("Compare resume to job description...")
            >>> print(response)  # '{"scores": {"skills": 8, "experience": 7, ...}}'
        """
        # Check if the client was successfully initialized
        if self.client is None:
            logger.error("Groq Llama client not initialized. Cannot make API call.")
            return None

        # Retry configuration for handling rate limits (HTTP 429)
        # Groq free tier: 30 req/min, 100K tokens/day
        max_retries = 4          # Total attempts before giving up
        base_wait_seconds = 30   # Initial wait time on rate limit

        # Attempt the API call with retries
        for attempt in range(1, max_retries + 1):
            try:
                # Record the start time to measure API call duration
                start_time = time.time()

                # Log the API call (include attempt number if retrying)
                if attempt == 1:
                    logger.info(f"Calling Groq API [Llama 3.3 70B] "
                                f"(model: {self.model_name})...")
                else:
                    logger.info(f"Calling Groq API [Llama 3.3 70B] "
                                f"(model: {self.model_name}) [Retry {attempt}/{max_retries}]...")
                logger.debug(f"Prompt length: {len(prompt)} characters")

                # Make the API call using Groq's chat completions endpoint
                response = self.client.chat.completions.create(
                    model=self.model_name,  # "llama-3.3-70b-versatile"
                    messages=[
                        {
                            "role": "system",  # System message for evaluation tasks
                            "content": (
                                "You are a precise evaluation and analysis assistant. "
                                "Always respond with valid JSON only. "
                                "Do not include any text, markdown, or code blocks "
                                "outside the JSON object."
                            )
                        },
                        {
                            "role": "user",    # User message with the actual prompt
                            "content": prompt
                        }
                    ],
                    temperature=self.config["temperature"],  # 0.1 for consistent scoring
                    max_tokens=self.config["max_tokens"],     # 4096 tokens
                    top_p=self.config.get("top_p", 0.9),      # Nucleus sampling
                )

                # Extract the response text from the chat completion response
                result_text = response.choices[0].message.content

                # Calculate elapsed time and update stats
                elapsed = time.time() - start_time
                self.call_count += 1
                self.total_time += elapsed

                # Log successful call with timing and response length
                logger.info(f"Groq Llama call completed in {elapsed:.2f}s "
                            f"(response: {len(result_text)} chars)")

                return result_text

            except Exception as e:
                error_str = str(e)

                # Check if the error is a rate limit (429)
                # Example: "Error code: 429 - {'error': {'message': 'Rate limit reached...'}}"
                is_rate_limit = "429" in error_str or "rate_limit" in error_str.lower()

                if is_rate_limit and attempt < max_retries:
                    # Calculate wait time with linear backoff: 30s, 60s, 90s
                    wait_time = base_wait_seconds * attempt

                    # Try to extract server-suggested retry delay
                    # Example: "Please try again in 16m43.104s"
                    import re
                    retry_match = re.search(r'try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s',
                                            error_str)
                    if retry_match:
                        minutes = int(retry_match.group(1) or 0)
                        seconds = float(retry_match.group(2))
                        wait_time = (minutes * 60) + int(seconds) + 5  # +5s buffer

                    logger.warning(
                        f"Groq rate limit hit (attempt {attempt}/{max_retries}). "
                        f"Waiting {wait_time}s before retry..."
                    )
                    print(f"  ⏳ Groq rate limit reached. Waiting {wait_time}s "
                          f"before retry (attempt {attempt}/{max_retries})...")

                    # Wait before retrying
                    time.sleep(wait_time)
                else:
                    # Either not a rate limit error, or out of retries
                    logger.error(f"Groq Llama API call failed: {error_str}")
                    return None

        # Should not reach here, but return None as safety
        return None


# ============================================================================
# FUNCTION: create_engine (Factory Function)
# ============================================================================
def create_engine(engine_type: str, api_key: str) -> Optional[LLMEngine]:
    """
    Factory function to create the appropriate LLM engine instance.

    This function implements the Factory Pattern, allowing the caller to
    create an LLM engine by specifying a type string rather than directly
    instantiating the class. This decouples the caller from specific
    engine implementations.

    Args:
        engine_type (str): Type of engine to create.
                           "gemini_flash" -> Gemini 2.5 Flash (parsing)
                           "groq_llama" -> Llama 3.3 70B (matching)
        api_key (str): API key for the specific provider.
                       Example: "AIza..." for Gemini, "gsk_abc123..." for Groq

    Returns:
        Optional[LLMEngine]: An initialized LLM engine instance.

    Raises:
        ValueError: If engine_type is not recognized.

    Example:
        >>> gemini = create_engine("gemini_flash", api_key="AIza...")
        >>> print(type(gemini))  # <class 'GeminiFlashEngine'>
        >>> llama = create_engine("groq_llama", api_key="gsk_abc123")
        >>> print(type(llama))  # <class 'GroqLlamaEngine'>
    """
    # Map engine type strings to their corresponding class constructors
    # This dictionary acts as a registry of available engine types
    engine_registry = {
        "gemini_flash": GeminiFlashEngine,  # LLM 1: Gemini 2.5 Flash (parsing)
        "groq_llama": GroqLlamaEngine,      # LLM 2: Llama 3.3 70B (matching)
    }

    # Convert engine_type to lowercase for case-insensitive matching
    engine_type_lower = engine_type.lower()

    # Check if the requested engine type exists in our registry
    if engine_type_lower not in engine_registry:
        available = ", ".join(engine_registry.keys())
        error_msg = f"Unknown engine type: '{engine_type}'. Available: {available}"
        logger.error(error_msg)
        raise ValueError(error_msg)

    # Get the engine class from the registry
    engine_class = engine_registry[engine_type_lower]

    # Log and create the engine
    logger.info(f"Creating {engine_class.__name__} engine...")

    # Instantiate and return the engine with the provided API key
    return engine_class(api_key=api_key)


# ============================================================================
# FUNCTION: validate_api_keys
# ============================================================================
def validate_api_keys(gemini_key: Optional[str], groq_key: Optional[str]) -> bool:
    """
    Validate that both API keys (Gemini and Groq) are provided and non-empty.

    Since we use TWO LLMs from DIFFERENT providers, we need TWO API keys:
    - Gemini API key for Google Gemini 2.5 Flash (parsing)
    - Groq API key for Meta Llama 3.3 70B (matching)

    Args:
        gemini_key (Optional[str]): Google AI API key. Should start with "AIza".
                                     Example: "AIzaSyAV11NK6..."
        groq_key (Optional[str]): Groq API key. Should start with "gsk_".
                                   Example: "gsk_abc123..."

    Returns:
        bool: True if both keys are valid, False otherwise.

    Example:
        >>> validate_api_keys("AIzaSyAV11NK6...", "gsk_abc123")  # True
        >>> validate_api_keys(None, "gsk_abc123")  # False (missing Gemini key)
        >>> validate_api_keys("AIza...", "")  # False (empty Groq key)
    """
    # Check if Gemini API key is provided and non-empty
    if not gemini_key or not gemini_key.strip():
        logger.error("Gemini API key is missing or empty. "
                     "Get one at: https://aistudio.google.com/apikey")
        return False

    # Optional: Validate Gemini key format (should start with "AIza")
    if not gemini_key.startswith("AIza"):
        logger.warning("Gemini API key doesn't start with 'AIza'. "
                       "Make sure you have the correct key.")

    # Check if Groq API key is provided and non-empty
    if not groq_key or not groq_key.strip():
        logger.error("Groq API key is missing or empty. "
                     "Get one at: https://console.groq.com/keys")
        return False

    # Optional: Validate Groq key format (should start with "gsk_")
    if not groq_key.startswith("gsk_"):
        logger.warning("Groq API key doesn't start with 'gsk_'. "
                       "Make sure you have the correct key.")

    # Both keys are present and non-empty
    logger.info("Both API keys (Gemini + Groq) validated successfully")
    return True
