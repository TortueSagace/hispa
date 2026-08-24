"""Metrics computation for PIA benchmark"""

from typing import List
import numpy as np
import nltk
from nltk.translate.gleu_score import sentence_gleu
from rouge_score import rouge_scorer


# Download NLTK data if needed
try:
    nltk.data.find('punkt')
except:
    nltk.download('punkt', quiet=True)


class MetricComputer:
    """Compute various metrics for benchmark evaluation"""
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
    
    def compute_accuracy(self, predictions: List, references: List) -> float:
        """Compute classification accuracy"""
        if not predictions or not references:
            return 0.0
        
        # Filter valid pairs (non-None predictions)
        valid_pairs = [(p, r) for p, r in zip(predictions, references) if p is not None]
        if not valid_pairs:
            return 0.0
        
        predictions, references = zip(*valid_pairs)
        correct = sum(1 for p, r in zip(predictions, references) if p == r)
        return correct / len(predictions)
    
    def compute_rouge1(self, predictions: List[str], references: List[str]) -> float:
        """Compute ROUGE-1 F1 score"""
        if not predictions or not references:
            return 0.0
        
        scores = []
        for pred, ref in zip(predictions, references):
            if pred and ref:
                score = self.rouge_scorer.score(ref, pred)
                scores.append(score['rouge1'].fmeasure)
            else:
                scores.append(0.0)
        
        return np.mean(scores) if scores else 0.0
    
    def compute_gleu(self, predictions: List[str], references: List[str]) -> float:
        """Compute GLEU score"""
        if not predictions or not references:
            return 0.0
        
        scores = []
        for pred, ref in zip(predictions, references):
            if pred and ref:
                try:
                    pred_tokens = nltk.word_tokenize(pred)
                    ref_tokens = nltk.word_tokenize(ref)
                    score = sentence_gleu([ref_tokens], pred_tokens)
                    scores.append(score)
                except:
                    scores.append(0.0)
            else:
                scores.append(0.0)
        
        return np.mean(scores) if scores else 0.0
    
    def compute_metric(self, predictions: List, references: List, metric_type: str) -> float:
        """
        Compute metric based on type
        
        Args:
            predictions: List of predictions
            references: List of reference labels/texts
            metric_type: One of "accuracy", "rouge", "gleu"
        
        Returns:
            Metric score (0.0 to 1.0)
        """
        if metric_type == "accuracy":
            return self.compute_accuracy(predictions, references)
        elif metric_type == "rouge":
            return self.compute_rouge1(predictions, references)
        elif metric_type == "gleu":
            return self.compute_gleu(predictions, references)
        else:
            raise ValueError(f"Unknown metric type: {metric_type}")


def parse_output(output: str, task_code: str, label_space: List[str]) -> str:
    """
    Parse model output to extract label or text
    
    Args:
        output: Raw model output
        task_code: Task code (e.g., "SA", "GC")
        label_space: Valid labels for classification tasks (empty for generation)
    
    Returns:
        Parsed prediction (label or text)
    """
    if not output:
        return None
    
    output_clean = output.strip()
    
    if not label_space:
        # Free-form tasks - return cleaned output
        return output_clean.split('\n')[0] if output_clean else ""
    
    # Classification tasks - extract label
    output_lower = output_clean.lower()
    
    # Direct label matching (search in first 200 chars)
    for label in label_space:
        if label.lower() in output_lower[:200]:
            return label
    
    # Check synonyms
    synonyms = {
        "positive": ["pos", "good", "great", "excellent", "+", "favorable"],
        "negative": ["neg", "bad", "terrible", "awful", "-", "unfavorable"],
        "spam": ["spam", "junk", "unwanted"],
        "ham": ["ham", "legitimate", "not spam", "valid"],
        "duplicate": ["duplicate", "same", "equivalent", "yes", "match"],
        "not": ["not", "different", "no", "distinct"],
        "entail": ["entail", "follows", "yes", "true"],
        "hateful": ["hateful", "offensive", "toxic", "hate"],
        "other": ["other", "neither", "normal", "neutral"]
    }
    
    for label in label_space:
        if label in synonyms:
            for syn in synonyms[label]:
                if syn in output_lower[:200]:
                    return label
    
    # Try matching first few words against labels
    words = output_clean.lower().split()[:10]
    for word in words:
        for label in label_space:
            if word == label.lower():
                return label
    
    # Return None if unparseable
    return None