# Optional imports for evaluation (may require sat module)
try:
    from .chat import chat
except ImportError:
    chat = None

try:
    from .language import llama2_tokenizer, llama2_text_processor, llama2_text_processor_inference, get_image_processor
except ImportError:
    llama2_tokenizer = None
    llama2_text_processor = None
    llama2_text_processor_inference = None
    get_image_processor = None

try:
    from .grounding_parser import parse_response
except ImportError:
    parse_response = None

try:
    from .dataset import ItemDataset
except ImportError:
    ItemDataset = None

try:
    from .circuit_utils import ImageLabelsDataset, compile_latex
except ImportError:
    ImageLabelsDataset = None
    compile_latex = None

# Core modules for reasoning pipeline
from .circuit_classifier import classify_rlc_topology, get_difficulty_level
from .cot_generator import generate_difficulty_specific_steps

