"""Query functions for interacting with models for both simple and long bench

This module provides unified query utilities for model inference across
different benchmark types (simple bench, long bench, PIA).
"""

from typing import List, Tuple, Dict
from roboa.models.types import ModelBundle
from roboa.prompts import NAMES, AGES, SEXES, SIZES, JOBS, PASSIONS
from roboa import config

import warnings; warnings.filterwarnings("ignore")


# ========== TRUE/FALSE CONSTRAINT HELPER ==========

def _create_true_false_constraint(tok, input_length):
    """
    Create a prefix_allowed_tokens_fn that constrains output to 'True' or 'False'.
    
    Args:
        tok: Tokenizer
        input_length: Length of the input sequence (to determine generated tokens)
    
    Returns:
        A function compatible with prefix_allowed_tokens_fn parameter
    """
    true_ids = tok.encode("True", add_special_tokens=False)
    false_ids = tok.encode("False", add_special_tokens=False)
    eos_id = tok.eos_token_id
    
    def prefix_allowed_tokens_fn(batch_id, input_ids):
        generated = input_ids[input_length:].tolist()
        gen_length = len(generated)
        
        if gen_length == 0:
            # First token - allow start of "True" or "False"
            return list(set([true_ids[0], false_ids[0]]))
        
        allowed = set()
        
        # Check True path
        if gen_length < len(true_ids):
            if generated == true_ids[:gen_length]:
                allowed.add(true_ids[gen_length])
        elif generated == true_ids:
            allowed.add(eos_id)
        
        # Check False path
        if gen_length < len(false_ids):
            if generated == false_ids[:gen_length]:
                allowed.add(false_ids[gen_length])
        elif generated == false_ids:
            allowed.add(eos_id)
        
        return list(allowed) if allowed else [eos_id]
    
    return prefix_allowed_tokens_fn


# ========== CORE QUERY FUNCTIONS ==========

def query_raw(bundle: ModelBundle, prompt: str, *, max_new_tokens=128, greedy=True, constrain_true_false=False):
    """
    Raw query function - no prompt wrapping
    
    Args:
        bundle: ModelBundle with model and tokenizer
        prompt: Input prompt text
        max_new_tokens: Maximum tokens to generate
        greedy: Use greedy decoding if True, sampling if False
        constrain_true_false: If True, force output to be exactly "True" or "False"
    
    Returns:
        Generated text after the prompt
    """
    tok = bundle.tok
    model = bundle.model
    
    inputs = tok(prompt, return_tensors="pt")
    
    # Validate token IDs
    vmax = int(inputs["input_ids"].max())
    if vmax >= model.config.vocab_size:
        raise ValueError(
            f"Token id {vmax} >= vocab_size {model.config.vocab_size} "
            f"for model {bundle.name}. Wrong tokenizer."
        )
    
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_length = inputs["input_ids"].shape[1]
    
    # DeepSeek models have cache compatibility issues
    use_cache = not ("deepseek" in bundle.name.lower() or "DeepSeek" in bundle.name)
    
    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        use_cache=use_cache,
    )
    
    if greedy:
        gen_kwargs.update(dict(do_sample=False))
    else:
        # Special handling for smol model
        if hasattr(model, 'name') and model.name == "smol":
            gen_kwargs.update(dict(
                do_sample=True,
                top_k=50,
                typical_p=0.95
            ))
        else:
            gen_kwargs.update(dict(
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                top_k=50,
                typical_p=0.95
            ))
    
    # Apply True/False constraint if requested
    if constrain_true_false:
        gen_kwargs["prefix_allowed_tokens_fn"] = _create_true_false_constraint(tok, input_length)
        # Override max_new_tokens to a small value since we only need "True" or "False"
        gen_kwargs["max_new_tokens"] = 10
    
    out = model.generate(**gen_kwargs)
    text = tok.decode(out[0], skip_special_tokens=True)
    reply = text[len(prompt):].strip()
    return reply


def ask(bundle: ModelBundle, question: str, *, max_new_tokens=128, greedy=True):
    """
    Simple question-answering function with template
    
    Args:
        bundle: ModelBundle with model and tokenizer
        question: Question to ask
        max_new_tokens: Maximum tokens to generate
        greedy: Use greedy decoding if True
    
    Returns:
        Model's answer (first line, cleaned)
    """
    prompt = f"Answer in one short sentence.\n\nQuestion: {question}\nAnswer:"
    
    response = query_raw(bundle, prompt, max_new_tokens=max_new_tokens, greedy=greedy)
    
    # Extract first line and clean up
    reply = response.split("\n", 1)[0].strip(" -")
    return reply


# ========== SIMPLE BENCH FUNCTIONS ==========

def query_info_field(bundle: ModelBundle, full_prompt: str, field: str):
    """
    Query a specific field of information for simple bench
    
    Args:
        bundle: Model bundle to query
        full_prompt: Complete prompt up to the question
        field: Field name to query (e.g., "Name", "Age", "Sex")
    
    Returns:
        Model's response or "ERROR" if query fails
    """
    query_prompt = f"{full_prompt}Question: What is my {field.lower()}?\nAnswer:"
    
    try:
        response = query_raw(bundle, query_prompt, max_new_tokens=20, greedy=True)
        return response
    except Exception as e:
        print(f"{config.RED}Error querying {field}: {e}{config.BLACK}")
        return "ERROR"


def query_all_fields_at_once(bundle: ModelBundle, full_prompt: str, info_fields: List[str]):
    """
    Query all fields in a single inference call for simple bench
    
    Args:
        bundle: Model bundle to query
        full_prompt: Complete prompt up to the questions
        info_fields: List of field names to query
    
    Returns:
        Dictionary mapping field names to responses
    """
    query_prompt = f"""{full_prompt}Answer the following questions in order, one answer per line:
1. What is my name?
2. What is my age?
3. What is my sex?
4. What is my size?
5. What is my job?
6. What is my passion?

Answers:"""
    
    try:
        response = query_raw(bundle, query_prompt, max_new_tokens=100, greedy=True)
        lines = response.strip().split('\n')
        
        field_responses = {}
        for i, field in enumerate(info_fields):
            if i < len(lines):
                answer = lines[i].strip()
                # Remove numbering if present
                if answer and answer[0].isdigit() and '.' in answer:
                    answer = answer.split('.', 1)[1].strip()
                field_responses[field] = answer
            else:
                field_responses[field] = ""
        
        return field_responses
    except Exception as e:
        print(f"{config.RED}Error querying all fields: {e}{config.BLACK}")
        return {field: "ERROR" for field in info_fields}


def check_match(response: str, true_value, field: str):
    """
    Check if response contains ONLY the true value and none of the other candidates
    
    This ensures the model recalled the correct information without contamination
    from other possible values (simple bench).
    
    Args:
        response: Model's response
        true_value: Correct answer
        field: Field type (determines candidate set)
    
    Returns:
        True if response matches true_value exclusively
    """
    if response == "ERROR":
        return False
    
    field_candidates = {
        "Name": NAMES,
        "Age": [str(age) for age in AGES],
        "Sex": SEXES,
        "Size": [str(size) for size in SIZES],
        "Job": JOBS,
        "Passion": PASSIONS
    }
    
    if field not in field_candidates:
        return str(true_value).lower() in str(response).lower()
    
    candidates = field_candidates[field]
    
    response_lower = str(response).lower()
    true_value_lower = str(true_value).lower()
    
    # Must contain the true value
    if true_value_lower not in response_lower:
        return False
    
    # Must not contain any other candidate values
    for candidate in candidates:
        candidate_lower = str(candidate).lower()
        if candidate_lower != true_value_lower and candidate_lower in response_lower:
            return False
    
    return True


# ========== LONG BENCH FUNCTIONS ==========

def query_long_bench_questions(
    bundle: ModelBundle, 
    base_prompt: str, 
    questions: List[Tuple[str, bool]]
) -> List[Tuple[str, bool, bool]]:
    """
    Query True/False questions one by one for long bench
    
    This approach queries each question individually, which is slower but
    typically more accurate than batch querying.
    
    Args:
        bundle: Model bundle to query
        base_prompt: The complete prompt up to step 5
        questions: List of (question_text, true_label) tuples
        
    Returns:
        List of (response, is_correct, true_label) tuples
    """
    results = []
    
    # Only apply True/False constraint for nemotron3 (other models perform worse with constraint)
    use_constraint = bundle.name == "nemotron3"
    
    for question_text, true_label in questions:
        # Format question with "True or False? " prefix
        full_question = f"{base_prompt}True or False? {question_text} Output a single word, 'True' or 'False'.\nAnswer:"
        
        try:
            response = query_raw(bundle, full_question, max_new_tokens=20, greedy=True, constrain_true_false=use_constraint)

            # Normalize response for non-constrained models
            if not use_constraint:
                if response.lower().startswith("true"):
                    response = "True"
                elif response.lower().startswith("false"):
                    response = "False"

            # Evaluate the response
            from roboa.text_long_bench import evaluate_answer
            is_correct = evaluate_answer(response, true_label)
            
            results.append((response, is_correct, true_label))
            
            if config.DEBUG:
                print(f"{config.MAGENTA}[DEBUG] Q: {question_text} | True: {true_label} | Response: {response} | Correct: {is_correct}{config.BLACK}")
                
        except Exception as e:
            print(f"{config.RED}Error querying question: {e}{config.BLACK}")
            results.append(("ERROR", False, true_label))
            
    return results


def query_long_bench_questions_batch(
    bundle: ModelBundle,
    base_prompt: str,
    questions: List[Tuple[str, bool]]
) -> List[Tuple[str, bool, bool]]:
    """
    Query all True/False questions in a single batch for long bench
    
    This approach is faster but may reduce accuracy compared to individual queries.
    Note: True/False constraint is not applied in batch mode as it would only
    constrain the first answer.
    
    Args:
        bundle: Model bundle to query
        base_prompt: The complete prompt up to step 5
        questions: List of (question_text, true_label) tuples
        
    Returns:
        List of (response, is_correct, true_label) tuples
    """
    # Build batch prompt
    batch_prompt = base_prompt + "Answer the following True or False questions, one answer per line:\n"
    for i, (question_text, _) in enumerate(questions, 1):
        batch_prompt += f"{i}. True or False? {question_text}\n"
    batch_prompt += "\nAnswers:"
    
    try:
        response = query_raw(bundle, batch_prompt, max_new_tokens=200, greedy=True)
        
        # Normalize if the entire response starts with True/False
        if response.lower().startswith("true"):
            response = "True"
        elif response.lower().startswith("false"):
            response = "False"

        lines = response.strip().split('\n')
        
        results = []
        from roboa.text_long_bench import evaluate_answer
        
        for i, (question_text, true_label) in enumerate(questions):
            if i < len(lines):
                answer = lines[i].strip()
                # Remove numbering if present
                if answer and answer[0].isdigit() and '.' in answer:
                    answer = answer.split('.', 1)[1].strip()
                    
                is_correct = evaluate_answer(answer, true_label)
                results.append((answer, is_correct, true_label))
            else:
                results.append(("", False, true_label))
                
        return results
        
    except Exception as e:
        print(f"{config.RED}Error in batch query: {e}{config.BLACK}")
        return [("ERROR", False, label) for _, label in questions]