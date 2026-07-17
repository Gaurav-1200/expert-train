from abc import ABC, abstractmethod
from typing import Iterable, Tuple, Any

class BaseDataLoader(ABC):
    """
    An abstract class defining a get_subset(n) method that returns an iterable 
    of (image_path_or_image, prompt_text, ground_truth) tuples.
    """

    @abstractmethod
    def get_subset(self, n: int) -> Iterable[Tuple[Any, str, str]]:
        """
        Extracts a subset of size n for rapid profiling.
        
        Args:
            n (int): The number of samples to retrieve.
            
        Returns:
            Iterable[Tuple[Any, str, str]]: An iterable containing tuples of:
                - image: PIL Image or path to image
                - prompt_text: The string prompt/question
                - ground_truth: The target answer string
        """
        pass
