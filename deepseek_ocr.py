import os
import io
import tempfile
from typing import List, Optional, Union, Tuple

import torch
from PIL import Image

# PDF handling
try:
    import fitz  # PyMuPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("Warning: PyMuPDF not installed. PDF support will be disabled.")

from transformers import AutoModel, AutoTokenizer
from deepseek_ocr.modeling_deepseekocr import DeepseekOCRForCausalLM

class DeepOCR:
    """
    DeepSeek OCR class for extracting text from images and PDFs to markdown format.
    """
    
    def __init__(
        self,
        model_name: str = 'deepseek-ai/DeepSeek-OCR',
        default_prompt: str = "<image>\n<|grounding|>Convert the document to markdown. ",
        base_size: int = 1024,
        image_size: int = 640,
        crop_mode: bool = True
    ):
        """
        Initialize DeepOCR instance.
        
        Args:
            model_name: HuggingFace model name or path
            default_prompt: Default OCR prompt to use
            base_size: Base size for OCR processing
            image_size: Image size for OCR processing
            crop_mode: Whether to use crop mode
        """
        self.model_name = model_name
        self.default_prompt = default_prompt
        self.base_size = base_size
        self.image_size = image_size
        self.crop_mode = crop_mode
        
        # Model variables (lazy loading)
        self._model = None
        self._tokenizer = None
    
    def _load_model(self):
        """Load the model and tokenizer (lazy loading)"""
        if self._model is None or self._tokenizer is None:
            print("Loading model and tokenizer...")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, 
                trust_remote_code=True
            )
            self._model = DeepseekOCRForCausalLM.from_pretrained(
                self.model_name, 
                _attn_implementation='flash_attention_2', 
                trust_remote_code=False, 
                use_safetensors=True
            )
            self._model = self._model.eval().cuda().to(torch.bfloat16)
            print("Model loaded successfully!")
        return self._model, self._tokenizer
    
    def _pdf_to_images(self, pdf_path: str, dpi: int = 144) -> List[Image.Image]:
        """Convert PDF pages to PIL Images"""
        if not PDF_AVAILABLE:
            raise ImportError(
                "PyMuPDF is required for PDF processing. Install it with: pip install PyMuPDF"
            )
        
        images = []
        pdf_document = fitz.open(pdf_path)
        
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        
        for page_num in range(pdf_document.page_count):
            page = pdf_document[page_num]
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            Image.MAX_IMAGE_PIXELS = None
            
            img_data = pixmap.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Convert RGBA to RGB if needed
            if img.mode in ('RGBA', 'LA'):
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            
            images.append(img)
        
        pdf_document.close()
        return images
    
    def _process_image(
        self, 
        image: Image.Image, 
        prompt: str,
        base_size: Optional[int] = None,
        image_size: Optional[int] = None,
        crop_mode: Optional[bool] = None
    ) -> Tuple[str, Optional[Image.Image]]:
        """
        Process a single image with OCR and return markdown text and grounding image.
        
        Args:
            image: PIL Image object
            prompt: OCR prompt
            base_size: Base size for processing (uses instance default if None)
            image_size: Image size for processing (uses instance default if None)
            crop_mode: Crop mode flag (uses instance default if None)
        
        Returns:
            Tuple of (markdown_text, grounding_image)
            - markdown_text: Markdown text extracted from the image
            - grounding_image: PIL Image with bounding boxes (or None if not available)
        """
        model, tokenizer = self._load_model()
        
        # Use provided parameters or fall back to instance defaults
        base_size = base_size if base_size is not None else self.base_size
        image_size = image_size if image_size is not None else self.image_size
        crop_mode = crop_mode if crop_mode is not None else self.crop_mode
        
        # Save image temporarily (infer function needs a file path)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp_file:
            temp_image_path = tmp_file.name
            image.save(temp_image_path)
        
            # Run OCR inference - returns (markdown_text, grounding_image) directly
            output_text, grounding_image = model.infer(
                tokenizer,
                prompt=prompt,
                image_file=temp_image_path,
                output_path='',  # Empty - don't save to files
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                save_results=False,  # Don't save files, just return results
                test_compress=False
            )

            return output_text, grounding_image
    
    def _prepare_prompt(self, prompt: Optional[str] = None) -> str:
        """
        Prepare the OCR prompt, adding <image> tag if needed.
        
        Args:
            prompt: User-provided prompt (uses default if None)
        
        Returns:
            Prepared prompt string
        """
        if not prompt or prompt.strip() == "":
            prompt = self.default_prompt
        elif "<image>" not in prompt:
            prompt = "<image>\n" + prompt
        
        return prompt
    
    def extract_from_image(
        self,
        image: Union[str, Image.Image, bytes],
        prompt: Optional[str] = None,
        base_size: Optional[int] = None,
        image_size: Optional[int] = None,
        crop_mode: Optional[bool] = None
    ) -> Tuple[str, Optional[Image.Image]]:
        """
        Extract OCR text from an image and return as markdown with grounding image.
        
        Args:
            image: Image input - can be:
                - Path to image file (str)
                - PIL Image object
                - Image bytes
            prompt: Optional OCR prompt (uses default if None)
            base_size: Optional base size override
            image_size: Optional image size override
            crop_mode: Optional crop mode override
        
        Returns:
            Tuple of (markdown_text, grounding_image)
            - markdown_text: Markdown text extracted from the image
            - grounding_image: PIL Image with bounding boxes (or None if not available)
        
        Example:
            >>> ocr = DeepOCR()
            >>> markdown, grounding_img = ocr.extract_from_image("path/to/image.png")
        """
        # Load image if needed
        if isinstance(image, str):
            # File path
            image = Image.open(image).convert('RGB')
        elif isinstance(image, bytes):
            # Image bytes
            image = Image.open(io.BytesIO(image)).convert('RGB')
        elif not isinstance(image, Image.Image):
            raise TypeError(
                f"Unsupported image type: {type(image)}. "
                "Expected str (path), PIL.Image, or bytes."
            )
        
        # Prepare prompt
        prompt = self._prepare_prompt(prompt)
        
        # Process image
        return self._process_image(image, prompt, base_size, image_size, crop_mode)
    
    def extract_from_pdf(
        self,
        pdf: Union[str, bytes],
        prompt: Optional[str] = None,
        base_size: Optional[int] = None,
        image_size: Optional[int] = None,
        crop_mode: Optional[bool] = None,
        include_page_headers: bool = True
    ) -> Tuple[str, List[Image.Image]]:
        """
        Extract OCR text from a PDF and return as markdown with grounding images.
        
        Args:
            pdf: PDF input - can be:
                - Path to PDF file (str)
                - PDF bytes
            prompt: Optional OCR prompt (uses default if None)
            base_size: Optional base size override
            image_size: Optional image size override
            crop_mode: Optional crop mode override
            include_page_headers: Whether to include "=== Page N ===" headers
        
        Returns:
            Tuple of (markdown_text, grounding_images)
            - markdown_text: Combined markdown text from all PDF pages
            - grounding_images: List of PIL Images with bounding boxes (one per page)
        
        Example:
            >>> ocr = DeepOCR()
            >>> markdown, grounding_imgs = ocr.extract_from_pdf("path/to/document.pdf")
        """
        if not PDF_AVAILABLE:
            raise ImportError(
                "PyMuPDF is required for PDF processing. Install it with: pip install PyMuPDF"
            )
        
        # Prepare prompt
        prompt = self._prepare_prompt(prompt)
        
        # Handle PDF input
        temp_pdf_path = None
        try:
            if isinstance(pdf, bytes):
                # Save PDF bytes to temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_pdf:
                    tmp_pdf.write(pdf)
                    temp_pdf_path = tmp_pdf.name
                pdf_path = temp_pdf_path
            elif isinstance(pdf, str):
                # File path
                pdf_path = pdf
            else:
                raise TypeError(
                    f"Unsupported PDF type: {type(pdf)}. "
                    "Expected str (path) or bytes."
                )
            
            # Convert PDF to images
            images = self._pdf_to_images(pdf_path)
            
            if not images:
                raise ValueError("No pages found in PDF.")
            
            # Process each page
            all_results = []
            grounding_images = []
            for i, img in enumerate(images):
                output_text, grounding_img = self._process_image(
                    img, prompt, base_size, image_size, crop_mode
                )
                
                if include_page_headers:
                    all_results.append(f"=== Page {i + 1} ===\n{output_text}\n")
                else:
                    all_results.append(output_text)
                
                if grounding_img:
                    grounding_images.append(grounding_img)
            
            combined_text = "\n".join(all_results)
            return combined_text, grounding_images
        
        finally:
            # Clean up temporary PDF file if we created it
            if temp_pdf_path and os.path.exists(temp_pdf_path):
                os.unlink(temp_pdf_path)


if __name__ == "__main__":
    import sys
    
    # Initialize DeepOCR
    print("Initializing DeepOCR...")
    ocr = DeepOCR()
    
    # Test with image
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
        
        if input_path.lower().endswith('.pdf'):
            # Test PDF extraction
            print(f"\nExtracting text from PDF: {input_path}")
            try:
                markdown, grounding_images = ocr.extract_from_pdf(input_path)
                print("\n" + "="*50)
                print("Extracted Markdown:")
                print("="*50)
                print(markdown)
                print("="*50)
                print(f"\nGenerated {len(grounding_images)} grounding image(s) with bounding boxes")
                if len(grounding_images) > 0:
                    # Save first grounding image as example
                    output_image_path = input_path.replace('.pdf', '_grounding.jpg')
                    grounding_images[0].save(output_image_path)
                    print(f"Saved first grounding image to: {output_image_path}")
            except Exception as e:
                print(f"Error processing PDF: {e}")
                import traceback
                traceback.print_exc()
        else:
            # Test image extraction
            print(f"\nExtracting text from image: {input_path}")
            try:
                markdown, grounding_image = ocr.extract_from_image(input_path)
                print("\n" + "="*50)
                print("Extracted Markdown:")
                print("="*50)
                print(markdown)
                print("="*50)
                if grounding_image:
                    # Save grounding image
                    output_image_path = input_path.rsplit('.', 1)[0] + '_grounding.jpg'
                    grounding_image.save(output_image_path)
                    print(f"\nSaved grounding image to: {output_image_path}")
            except Exception as e:
                print(f"Error processing image: {e}")
                import traceback
                traceback.print_exc()
    else:
        print("Usage:")
        print("  python deepseek_ocr.py <image_path>")
        print("  python deepseek_ocr.py <pdf_path>")
        print("\nExample:")
        print("  python deepseek_ocr.py document.png")
        print("  python deepseek_ocr.py document.pdf")

