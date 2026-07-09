"""
Article Rectification System

This is where you implement your article rectification logic.
The run() function receives AI-generated content and should return the corrected version.

Feel free to:
- Add additional modules, classes, or helper functions
- Load and compare with source articles
- Implement multi-step validation and correction strategies
- Use multiple LLM calls or different models
- Add confidence scoring and logging
"""


import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from litellm import completion
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

# Setup professional dual-stream logging (Outputs to both console and a running log file)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("pipeline_execution.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def load_prompt(version_filename: str) -> str:
    """Loads a specific prompt file from the versioned prompt registry."""
    prompt_path = Path("prompts") / version_filename
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt version file missing: {prompt_path}")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read().strip()

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=15),
    reraise=True
)
def _execute_llm_call(model: str, messages: list, api_key: str, api_base: str):
    """Executes LLM call with automated exponential fallback for free-tier rate limits."""
    return completion(
        model=model,
        messages=messages,
        api_key=api_key,
        api_base=api_base,
        temperature=0.0
    )

def run(ai_generated_content: str, source_content: str, prompt_version: str = "system_prompt_v2.txt") -> str:
    """
    Rectify an AI-generated article.
    
    Args:
        ai_generated_content: The AI-generated article text to be corrected
        
    Returns:
        str: The rectified article content
    """
    system_instruction = load_prompt(prompt_version)
    
    user_payload = (
        f"### GROUND-TRUTH SOURCE TEXT:\n{source_content}\n\n"
        f"### AI-GENERATED ARTICLE TO RECTIFY:\n{ai_generated_content}\n\n"
        f"Corrected Text:"
    )

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_payload}
    ]

    try:
        response = _execute_llm_call(
            model=os.getenv('LLM_MODEL_NAME'),
            messages=messages,
            api_key=os.getenv('LLM_API_KEY'),
            api_base=os.getenv('LLM_API_BASE')
        )
        
        # Programmatic Token Auditing (Essential for free-tier budget guardrails)
        usage = getattr(response, 'usage', None)
        if usage:
            p_tokens = getattr(usage, 'prompt_tokens', 0)
            c_tokens = getattr(usage, 'completion_tokens', 0)
            t_tokens = getattr(usage, 'total_tokens', 0)
            logger.info(f"Token Audit -> Prompt: {p_tokens} | Completion (Incl. Reasoning): {c_tokens} | Total: {t_tokens}")
        else:
            logger.warning("Token metrics unavailable for this execution block.")

        rectified_content = response.choices[0].message.content.strip()
        
        # Clean markdown code block envelopes if generated
        if rectified_content.startswith("```"):
            lines = rectified_content.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            rectified_content = "\n".join(lines).strip()
            
        return rectified_content

    except Exception as e:
        logger.error(f"Execution halted during API processing block: {e}")
        raise e
