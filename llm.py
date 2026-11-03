import os
import re
from typing import Any, Dict, List

from google import genai  # type: ignore
from google.genai import types  # type: ignore

DEFAULT_MODEL = "gemini-2.5-flash"


class GeminiLLM:
    """Class to handle interactions with Google's Gemini API."""

    def __init__(self, api_key: str, model_name: str = None):
        """Initialize the Gemini LLM with API key.

        Args:
            api_key: Gemini API key
            model_name: Gemini model to use (defaults to $GEMINI_MODEL or gemini-2.5-flash)
        """
        self.api_key = api_key
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        # Temperature 0: SQL generation should be deterministic
        self.config = types.GenerateContentConfig(temperature=0.0)

    def build_prompt(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Build the few-shot prompt from the question and the retrieved examples."""
        context = self._format_context(retrieved_chunks)
        return f"""
You are an AI assistant specialized in database queries and SQL.
The user asks a question in Arabic (or English). The examples below are similar
questions paired with their correct SQL queries. Use them to infer the table and
column names, and follow the same SQL style.

USER QUESTION:
{query}

RETRIEVED EXAMPLES:
{context}

Based on the above examples, generate ONLY the SQL query that answers the user's question.
Include NO explanations, comments, or additional text - JUST the raw SQL query without any markdown formatting.
"""

    def generate_response(self,
                          query: str,
                          retrieved_chunks: List[Dict[str, Any]],
                          language: str = "english") -> str:
        """Generate a SQL query using the Gemini API.

        Args:
            query: The user's question
            retrieved_chunks: Retrieved chunks from the vector database
            language: The language of the question (english or arabic)

        Returns:
            Generated SQL query only
        """
        prompt = self.build_prompt(query, retrieved_chunks)
        response = self.client.models.generate_content(
            model=self.model_name, contents=prompt, config=self.config)
        return self.extract_sql(response.text or "")

    @staticmethod
    def extract_sql(text: str) -> str:
        """Strip markdown code fences and surrounding whitespace from a model reply."""
        text = text.strip()
        match = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if match:
            text = match.group(1).strip()
        return text

    def _format_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks into a context string.

        Args:
            retrieved_chunks: Retrieved chunks from the vector database

        Returns:
            Formatted context string
        """
        formatted_context = ""

        for i, result in enumerate(retrieved_chunks):
            # Check if the result has 'entry' or 'chunk' key
            chunk = result.get('entry', result.get('chunk', {}))
            distance = result.get('score', 0.0)

            formatted_context += f"EXAMPLE {i+1} (distance: {distance:.4f}, lower is more similar):\n"
            formatted_context += f"- Question (English): {chunk.get('question', 'N/A')}\n"
            formatted_context += f"- Question (Arabic): {chunk.get('arabic', 'N/A')}\n"
            formatted_context += f"- SQL Query: {chunk.get('query', 'N/A')}\n"
            formatted_context += f"- Database: {chunk.get('db_id', 'N/A')}\n\n"

        return formatted_context

    def detect_language(self, text: str) -> str:
        """Detect if the input text is in Arabic or English.

        Args:
            text: Input text

        Returns:
            'arabic' or 'english'
        """
        # Simple detection based on character codes
        # Arabic Unicode range is from U+0600 to U+06FF
        arabic_chars = sum(1 for char in text if '؀' <= char <= 'ۿ')

        # If more than 15% of characters are Arabic, consider it Arabic
        if arabic_chars / max(len(text), 1) > 0.15:
            return "arabic"
        else:
            return "english"
