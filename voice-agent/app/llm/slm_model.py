"""
Small Language Model (SLM) for response generation.
Supports: Phi-2, Gemma, Qwen
"""

import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

logger = logging.getLogger(__name__)


class SLMModel:
    """Small Language Model wrapper."""
    
    def __init__(self, model_name="microsoft/phi-2", device="cuda", 
                 use_quantization=True, max_tokens=100):
        """
        Initialize SLM.
        
        Args:
            model_name (str): HuggingFace model name
            device (str): Device - cuda or cpu
            use_quantization (bool): Use 8-bit quantization for lower memory
            max_tokens (int): Max response length
        """
        self.model_name = model_name
        self.device = device
        self.max_tokens = max_tokens
        self.use_quantization = use_quantization
        
        logger.info(f"Loading model: {model_name}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Load model with optional quantization
            if use_quantization and device == "cuda":
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    load_in_8bit=True,
                    device_map="auto"
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,
                    device_map=None
                )
                if device == "cpu":
                    self.model = self.model.to(device)
            
            logger.info("Model loaded successfully")
        
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def generate_response(self, prompt, max_length=None, temperature=0.7):
        """
        Generate response from text input.
        
        Args:
            prompt (str): Input text
            max_length (int): Max response length (uses default if None)
            temperature (float): Sampling temperature (0.0-1.0)
        
        Returns:
            str: Generated response
        """
        logger.info(f"Generating response for: {prompt}")
        
        try:
            max_length = max_length or self.max_tokens
            
            inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
            
            outputs = self.model.generate(
                inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Remove the input prompt from response
            response = response.replace(prompt, "").strip()
            
            logger.info(f"Response: {response}")
            return response
        
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise
