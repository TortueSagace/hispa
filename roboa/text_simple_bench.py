"""Text processing and caching utilities"""

import re

import warnings; warnings.filterwarnings("ignore")

# Global variables for custom text
CUSTOM_TEXT_FILE = "./data/NeurIPS_2025_dummy_text.txt"
CUSTOM_TEXT_WORDS = []
CUSTOM_TEXT_SENTENCES = []

class TextCache:
    """Efficient caching system for custom text extraction"""
    
    def __init__(self):
        self.cache = {}
        self.sentence_word_counts = []
        self.sentences = []
        self.initialized = False
        
    def initialize(self, sentences):
        """Initialize cache with sentence data"""
        self.sentences = sentences
        self.sentence_word_counts = [len(s.split()) for s in sentences]
        self.initialized = True
        
    def get_text(self, num_words):
        """Get cached text or compute and cache it
        
        Note: Removed start_offset parameter - all requests for the same 
        num_words get the same text for true caching benefits.
        """
        if num_words == 0:
            return ""
            
        # Simple cache key - just the number of words
        cache_key = num_words
        
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        text = self._extract_text(num_words)
        self.cache[cache_key] = text
        
        return text
    
    def _extract_text(self, num_words):
        """Internal method to extract text
        
        Always starts from sentence 0 for consistency and caching benefits.
        Ensures text ends with a newline.
        """
        if not self.initialized or len(self.sentences) == 0:
            text = generate_lorem_ipsum(num_words)
            return text + "\n" if not text.endswith("\n") else text
        
        # Always start from the beginning for consistent caching
        sentence_idx = 0
        sentences_to_use = []
        current_word_count = 0
        
        safety = 0
        while True:
            sentence = self.sentences[sentence_idx]
            sentences_to_use.append(sentence)
            current_word_count += self.sentence_word_counts[sentence_idx]
            sentence_idx = (sentence_idx + 1) % len(self.sentences)
            
            # Stop when we have enough words and don't end with a question
            if current_word_count >= num_words and not sentences_to_use[-1].strip().endswith('?'):
                break
            
            safety += 1
            if safety > len(self.sentences) * 2:
                break
        
        # Join with spaces and ensure ending with newline
        text = " ".join(sentences_to_use)
        return text + "\n" if not text.endswith("\n") else text
    
    def preload_for_experiment(self, l_values, n_samples=None):
        """Preload cache for all L values
        Note: n_samples parameter kept for compatibility but ignored -
        we cache once per L value, not per sample.
        """
        if not self.initialized:
            return
            
        from roboa import config
        if n_samples is not None:
            print(f"{config.RED}Warning: n_samples parameter is ignored in preload_for_experiment from the 16th of October 2025, but kept for compatibility.{config.BLACK}")
            
        print(f"{config.CYAN}Preloading text cache for {len(l_values)} L values...{config.BLACK}")
        
        for l_val in l_values:
            self.get_text(l_val)
        
        print(f"{config.GREEN}Cached {len(self.cache)} unique text segments{config.BLACK}")
        
    def clear(self):
        """Clear the cache to free memory"""
        self.cache.clear()
        
    def get_cache_stats(self):
        """Get statistics about cache usage"""
        return {
            "entries": len(self.cache),
            "memory_estimate_mb": sum(len(text) for text in self.cache.values()) / (1024 * 1024)
        }

# Global text cache instance
text_cache = TextCache()

def generate_lorem_ipsum(num_words):
    """Generate lorem ipsum text with specified number of words"""
    if num_words == 0:
        return ""
    
    try:
        import lorem
        text = ""
        words = []
        while len(words) < num_words:
            text += lorem.sentence() + " "
            words = text.split()
        
        words = words[:num_words]
        return " ".join(words)
    except ImportError:
        sample_words = ["lorem", "ipsum", "dolor", "sit", "amet", "consectetur", 
                       "adipiscing", "elit", "sed", "do", "eiusmod", "tempor"]
        result = []
        for i in range(num_words):
            result.append(sample_words[i % len(sample_words)])
        return " ".join(result)

def load_custom_text_optimized(filepath=CUSTOM_TEXT_FILE):
    """Load and process custom text file with caching support"""
    global CUSTOM_TEXT_WORDS, CUSTOM_TEXT_SENTENCES, text_cache
    from roboa import config
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        CUSTOM_TEXT_SENTENCES = [s.strip() for s in sentences if s.strip()]
        CUSTOM_TEXT_WORDS = text.split()
        
        text_cache.initialize(CUSTOM_TEXT_SENTENCES)
        
        if config.DEBUG:
            print(f"{config.MAGENTA}Custom text loaded with {len(CUSTOM_TEXT_WORDS)} words and {len(CUSTOM_TEXT_SENTENCES)} sentences.{config.BLACK}")
        
        return True
    except FileNotFoundError:
        print(f"{config.RED}Error: File '{filepath}' not found!{config.BLACK}")
        print(f"{config.YELLOW}Falling back to lorem ipsum generator.{config.BLACK}")
        return False
    except Exception as e:
        print(f"{config.RED}Error loading custom text: {e}{config.BLACK}")
        print(f"{config.YELLOW}Falling back to lorem ipsum generator.{config.BLACK}")
        return False

def extract_custom_text_cached(num_words, start_offset=None):
    """Cached version of extract_custom_text
    
    Note: start_offset parameter kept for compatibility but ignored - 
    all requests for the same num_words get the same text.
    """
    if len(CUSTOM_TEXT_WORDS) == 0:
        text = generate_lorem_ipsum(num_words)
        return text + "\n" if not text.endswith("\n") else text
    
    return text_cache.get_text(num_words)

def validate_L_parameter(L):
    """Validate that L parameter doesn't exceed available text"""
    from roboa import config
    
    if len(CUSTOM_TEXT_WORDS) == 0:
        print(f"{config.YELLOW}Custom text not loaded. L parameter will use lorem ipsum.{config.BLACK}")
        return L
    
    max_words = len(CUSTOM_TEXT_WORDS)
    
    if isinstance(L, int):
        if L > max_words:
            print(f"{config.YELLOW}Warning: L={L} exceeds available words ({max_words}). Text will cycle.{config.BLACK}")
        return L
    elif isinstance(L, list):
        validated = []
        for l_val in L:
            if l_val > max_words:
                print(f"{config.YELLOW}Warning: L={l_val} exceeds available words ({max_words}). Text will cycle.{config.BLACK}")
            validated.append(l_val)
        return validated
    else:
        return L

# Try to load custom text on import
custom_text_loaded = load_custom_text_optimized()