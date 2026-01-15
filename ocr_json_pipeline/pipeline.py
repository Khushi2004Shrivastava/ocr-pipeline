from pathlib import Path
from .preprocess import preprocess
from .ocr import get_ocr_engine
from .postprocess import clean_text, save_json


class OCRPipeline:
    def __init__(self, model_name="microsoft/Florence-2-base", use_llm=False, llm_model="qwen2:0.5b"):
        self.ocr = get_ocr_engine(model_name)
        self.use_llm = use_llm
        self.llm_parser = None
        
        if use_llm:
            from .llm_parser import get_llm_parser
            self.llm_parser = get_llm_parser(model=llm_model)
    
    def process_image(self, image_path, max_image_size=1024):
        image_path = Path(image_path)
        
        # Preprocess
        image = preprocess(image_path, max_size=max_image_size)
        
        # Extract text
        raw_text = self.ocr.extract_text(image)
        raw_text = clean_text(raw_text)
        
        # Build output
        output = {
            "source": str(image_path),
            "raw_text": raw_text,
            "metadata": {"image_size": image.size}
        }
        
        # Use LLM to structure
        if self.use_llm and self.llm_parser:
            output["structured_data"] = self.llm_parser.structure_document(raw_text)
        
        return output


def process(image_path, **kwargs):
    pipeline = OCRPipeline()
    return pipeline.process_image(image_path, **kwargs)
