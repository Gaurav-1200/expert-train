from datasets import load_dataset
from typing import Iterable, Tuple, Any
from PIL import Image
from .base_loader import BaseDataLoader

class TextVQALoader(BaseDataLoader):
    """
    A loader for the TextVQA dataset.
    Extracts a specified subset for rapid profiling.
    """
    def __init__(self, split: str = "validation"):
        super().__init__()
        # Load the textvqa dataset from huggingface
        self.dataset = load_dataset("textvqa", split=split)

    def get_subset(self, n: int = 100) -> Iterable[Tuple[Any, str, str]]:
        """
        Extracts a subset of exactly n images.
        
        Args:
            n (int): The number of samples to retrieve. Defaults to 100.
            
        Returns:
            Iterable[Tuple[Any, str, str]]: An iterable containing tuples of:
                - image: PIL Image
                - prompt_text: The string prompt/question
                - ground_truth: The target answer string
        """
        # We take the first n samples
        #first check if the dataset has N images? print the size of dataset
        print(f"Dataset size: {len(self.dataset)}")
        if(len(self.dataset))>n:
            subset = self.dataset.select(range(n))
        else:
            #throw an error, user must know the size of dataset
            raise ValueError(f"Dataset size is {len(self.dataset)}, but user requested {n} samples")
        
        for item in subset:
            image = item["image"]
            question = item["question"]
            # TextVQA has multiple answers, we just use the first one or a joined string
            # For profiling, the ground truth doesn't strictly matter as much as the prompt
            answers = item.get("answers", [""])
            ground_truth = answers[0] if isinstance(answers, list) and len(answers) > 0 else answers
            
            yield image, question, ground_truth
