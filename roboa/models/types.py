"""Type definitions for models"""

from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer

import warnings; warnings.filterwarnings("ignore")

@dataclass
class ModelBundle:
    """Bundle containing model, tokenizer, and name"""
    name: str
    model: AutoModelForCausalLM
    tok: AutoTokenizer