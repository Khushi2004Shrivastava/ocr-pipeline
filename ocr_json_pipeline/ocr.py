from transformers import AutoProcessor, AutoModelForCausalLM
from PIL import Image
import torch


class FlorenceOCR:
    """Florence-2 based OCR engine."""
    
    def __init__(self, model_name: str = "microsoft/Florence-2-base", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading Florence-2 on {self.device}...")
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            attn_implementation="eager"
        ).to(self.device).eval()
        
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        print("Model loaded successfully!")
    
    def _run_inference(self, image, task_prompt, text_input=None):
        if text_input:
            prompt = task_prompt + text_input
        else:
            prompt = task_prompt
        
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=1,
                do_sample=False,
                use_cache=False
            )
        
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            generated_text,
            task=task_prompt,
            image_size=(image.width, image.height)
        )
        return parsed
    
    def extract_text(self, image):
        result = self._run_inference(image, "<OCR>")
        return result.get("<OCR>", "")
    
    def extract_text_with_regions(self, image):
        result = self._run_inference(image, "<OCR_WITH_REGION>")
        return result.get("<OCR_WITH_REGION>", {})
    
    def describe_image(self, image):
        result = self._run_inference(image, "<MORE_DETAILED_CAPTION>")
        return result.get("<MORE_DETAILED_CAPTION>", "")


_ocr_instance = None


def get_ocr_engine(model_name="microsoft/Florence-2-base"):
    global _ocr_instance
    if _ocr_instance is None:
        _ocr_instance = FlorenceOCR(model_name)
    return _ocr_instance
