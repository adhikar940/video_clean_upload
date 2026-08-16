import os
import re


def is_english_text(text: str) -> bool:
    """Check if text is English (contains Latin letters, is ASCII, and has no non-Latin/Devanagari scripts)."""
    if not text or not str(text).strip():
        return False
    text = str(text).strip()
    # If contains Devanagari (\u0900-\u097F) or is not ASCII, it is not English
    if re.search(r'[\u0900-\u097F]', text) or not text.isascii():
        return False
    # Must contain at least one English letter
    return bool(re.search(r'[a-zA-Z]', text))


#     # Different model sizes - choose based on your needs

#     # Smallest - 218 MB (fastest, lower quality)
#     # MODEL_NAME = "facebook/nllb-200-distilled-54M"

#     # # Medium - 1.2 GB (good balance) ✅ RECOMMENDED
#     # MODEL_NAME = "facebook/nllb-200-distilled-600M"

#     # # Large - 2.5 GB (better quality)
#     # MODEL_NAME = "facebook/nllb-200-distilled-1.3B"

#     # # Largest - 6.6 GB (best quality, slower)
#     # MODEL_NAME = "facebook/nllb-200-3.3B"


MODEL_DIR = "./nllb_model"
MODEL_NAME = "facebook/nllb-200-distilled-600M"

INDIAN_LANGUAGES = {
    "Hindi": "hin_Deva",
    "English": "eng_Latn",
    "Bengali": "ben_Beng",
    "Marathi": "mar_Deva",
    "Telugu": "tel_Telu",
    "Tamil": "tam_Taml",
    "Gujarati": "guj_Gujr",
    "Urdu": "urd_Arab",
    "Kannada": "kan_Knda",
    "Odia": "ory_Orya",
    "Malayalam": "mal_Mlym",
    "Punjabi": "pan_Guru",
    "Assamese": "asm_Beng"
}

class OfflineTranslator:
    def __init__(self, model_dir=MODEL_DIR):
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            self.device = "cpu"
        self.model_dir = model_dir
        self.tokenizer = None
        self.model = None
        self._initialize()
    
    def _initialize(self):
        """Initialize model"""
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        except ImportError as e:
            raise RuntimeError("transformers is required for OfflineTranslator. Install with pip install transformers torch") from e

        if os.path.exists(self.model_dir) and os.path.exists(f"{self.model_dir}/config.json"):
            print("📂 Loading model from local directory (OFFLINE mode)...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir, 
                local_files_only=True,
                src_lang="eng_Latn"  # Default source language
            )
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_dir, 
                local_files_only=True
            )
            print("✅ Model loaded successfully (offline)!")
        else:
            print("📥 Downloading model for the first time...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                MODEL_NAME,
                src_lang="eng_Latn"
            )
            self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
            
            os.makedirs(self.model_dir, exist_ok=True)
            self.tokenizer.save_pretrained(self.model_dir)
            self.model.save_pretrained(self.model_dir)
            
            print(f"✅ Model saved to {self.model_dir}")
        
        self.model = self.model.to(self.device)
        print(f"🖥️  Running on: {self.device.upper()}\n")
    
    def _get_lang_id(self, lang_code):
        """Get language ID token"""
        # Method 1: Try convert_tokens_to_ids
        try:
            return self.tokenizer.convert_tokens_to_ids(lang_code)
        except:
            pass
        
        # Method 2: Try lang_code_to_id (for newer versions)
        try:
            return self.tokenizer.lang_code_to_id[lang_code]
        except:
            pass
        
        # Method 3: Encode and get first token
        encoded = self.tokenizer.encode(lang_code, add_special_tokens=False)
        if encoded:
            return encoded[0]
        
        raise ValueError(f"Could not get language ID for {lang_code}")
    
    def translate(self, text, src_lang, tgt_lang):
        """Translate text between languages"""
        src_code = INDIAN_LANGUAGES[src_lang]
        tgt_code = INDIAN_LANGUAGES[tgt_lang]
        
        # Set source language
        self.tokenizer.src_lang = src_code
        
        # Tokenize
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        
        # Get target language ID
        tgt_lang_id = self._get_lang_id(tgt_code)
        
        # Generate
        translated_tokens = self.model.generate(
            **inputs,
            forced_bos_token_id=tgt_lang_id,
            max_length=512,
            num_beams=5,
            early_stopping=True
        )
        
        translation = self.tokenizer.batch_decode(
            translated_tokens, 
            skip_special_tokens=True
        )[0]
        
        return translation
    
    def batch_translate(self, texts, src_lang, tgt_lang):
        """Translate multiple texts"""
        src_code = INDIAN_LANGUAGES[src_lang]
        tgt_code = INDIAN_LANGUAGES[tgt_lang]
        
        self.tokenizer.src_lang = src_code
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.device)
        
        tgt_lang_id = self._get_lang_id(tgt_code)
        
        translated_tokens = self.model.generate(
            **inputs,
            forced_bos_token_id=tgt_lang_id,
            max_length=512,
            num_beams=5
        )
        
        translations = self.tokenizer.batch_decode(
            translated_tokens, 
            skip_special_tokens=True
        )
        
        return translations
def save_to_html(results, filename="translations.html"):
    """Save translations to an HTML file for proper viewing"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Translation Results</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 1200px;
                margin: 50px auto;
                padding: 20px;
                background-color: #f5f5f5;
            }
            h1 {
                color: #333;
                text-align: center;
            }
            .translation-box {
                background: white;
                padding: 20px;
                margin: 15px 0;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }
            .lang-label {
                font-weight: bold;
                color: #2196F3;
                font-size: 14px;
                margin-bottom: 5px;
            }
            .text-content {
                font-size: 20px;
                line-height: 1.6;
                padding: 10px;
                border-left: 4px solid #2196F3;
                margin-top: 5px;
            }
            .english {
                background-color: #E3F2FD;
            }
            .indian-lang {
                background-color: #FFF9C4;
            }
            table {
                width: 100%;
                background: white;
                border-radius: 8px;
                overflow: hidden;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                margin: 20px 0;
            }
            th {
                background-color: #2196F3;
                color: white;
                padding: 15px;
                text-align: left;
            }
            td {
                padding: 15px;
                border-bottom: 1px solid #ddd;
                font-size: 18px;
            }
            tr:hover {
                background-color: #f5f5f5;
            }
        </style>
    </head>
    <body>
        <h1>🌐 Translation Results</h1>
    """
    
    for result in results:
        html_content += f"""
        <div class="translation-box">
            <div class="lang-label">{result['src_lang']} → {result['tgt_lang']}</div>
            <div class="text-content english"><strong>Source:</strong> {result['source']}</div>
            <div class="text-content indian-lang"><strong>Translation:</strong> {result['translation']}</div>
        </div>
        """
    
    html_content += """
    </body>
    </html>
    """
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"\n✅ Results saved to: {os.path.abspath(filename)}")
    print(f"📂 Open this file in your browser to see proper Unicode text!\n")

# Usage Example
if __name__ == "__main__":
    translator = OfflineTranslator()
    
    # Collect results
    results = []
    
    # Example 1: English to Hindi
    # text = "Hello, how are you?"
    # hindi = translator.translate(text, "English", "Hindi")
    # results.append({
    #     'src_lang': 'English',
    #     'tgt_lang': 'Hindi',
    #     'source': text,
    #     'translation': hindi
    # })
    
    # Example 2: English to multiple languages
    # english_text = "Born into a wealthy family in Pretoria, South Africa, Musk emigrated in 1989 to Canada; he has Canadian citizenship since his mother was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California to pursue business ventures. In 1995, Musk co-founded the software company Zip2. Following its sale in 1999, he co-founded X.com, an online payment company that later merged to form PayPal, which was acquired by eBay in 2002. Musk also became an American citizen in 2002."
    # for lang in ["Tamil", "Bengali", "Telugu", "Gujarati", "Kannada", "Malayalam"]:
    #     translation = translator.translate(english_text, "English", lang)
    #     results.append({
    #         'src_lang': 'English',
    #         'tgt_lang': lang,
    #         'source': english_text,
    #         'translation': translation
    #     })
    
    #Example 3: Hindi to other languages
    hindi_text = "नमस्ते, आप कैसे हैं?"
    for lang in ["English", "Tamil", "Bengali", "Telugu"]:
        translation = translator.translate(hindi_text, "Hindi", lang)
        results.append({
            'src_lang': 'Hindi',
            'tgt_lang': lang,
            'source': hindi_text,
            'translation': translation
        })
    
    # Save to HTML
    save_to_html(results, "translations.html")
