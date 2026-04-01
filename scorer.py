# scorer.py
import re
import json
from langchain_nvidia_ai_endpoints import ChatNVIDIA
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatNVIDIA(
    model="meta/llama-3.3-70b-instruct",
    api_key=os.getenv("NVIDIA_API_KEY"),
    temperature=0.2,
    max_tokens=1024
)


def _truncate(text: str, max_chars: int = 8000) -> str:
    """Use first + last chunk so scorer sees intro and conclusion."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n\n[... middle truncated ...]\n\n" + text[-half:]


def score_paper(topic: str, paper_text: str) -> dict:
    """
    Ask the LLM to evaluate the paper across 4 dimensions.
    Returns a dict:
    {
        "content_quality":   {"score": int, "feedback": str},
        "structure":         {"score": int, "feedback": str},
        "language_grammar":  {"score": int, "feedback": str},
        "completeness":      {"score": int, "feedback": str},
        "overall":           int,
        "summary":           str
    }
    """

    excerpt = _truncate(paper_text)

    prompt = f"""
You are an expert academic evaluator. Score the following research paper on the topic:
"{topic}"

Evaluate across these 4 dimensions, each scored out of 25:

1. Content Quality (0-25): depth of analysis, accuracy, relevance to topic, use of examples/evidence
2. Structure & Formatting (0-25): logical flow, use of headings/subheadings, section organisation
3. Language & Grammar (0-25): clarity, academic tone, grammar, sentence quality
4. Completeness (0-25): coverage of all key aspects, introduction, body, conclusion all present

Return ONLY a valid JSON object in this exact format (no explanation outside JSON):

{{
  "content_quality":  {{ "score": <int 0-25>, "feedback": "<one sentence>" }},
  "structure":        {{ "score": <int 0-25>, "feedback": "<one sentence>" }},
  "language_grammar": {{ "score": <int 0-25>, "feedback": "<one sentence>" }},
  "completeness":     {{ "score": <int 0-25>, "feedback": "<one sentence>" }},
  "overall":          <sum of all four scores, 0-100>,
  "summary":          "<2-3 sentence overall assessment>"
}}

Paper excerpt:
{excerpt}
"""

    raw = llm.invoke(prompt).content.strip()

    # Strip markdown code fences if present
    raw = re.sub(r'^```(?:json)?\s*', '', raw)
    raw = re.sub(r'\s*```$', '', raw)

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: extract JSON object with regex
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            result = json.loads(match.group())
        else:
            result = {
                "content_quality":  {"score": 0, "feedback": "Could not parse score."},
                "structure":        {"score": 0, "feedback": "Could not parse score."},
                "language_grammar": {"score": 0, "feedback": "Could not parse score."},
                "completeness":     {"score": 0, "feedback": "Could not parse score."},
                "overall":          0,
                "summary":          "Scoring failed — please try again."
            }

    # Recalculate overall as a safety check
    try:
        result["overall"] = (
            result["content_quality"]["score"] +
            result["structure"]["score"] +
            result["language_grammar"]["score"] +
            result["completeness"]["score"]
        )
    except (KeyError, TypeError):
        pass

    return result
