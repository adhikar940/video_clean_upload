import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
import soundfile as sf

class IndicParlerTTS:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        
        # Load model
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(
            "ai4bharat/indic-parler-tts"
        ).to(self.device)
        
        self.tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
        self.description_tokenizer = AutoTokenizer.from_pretrained(
            self.model.config.text_encoder._name_or_path
        )
        
        # All 21 supported languages
        self.supported_languages = {
            "Assamese": "as",
            "Bengali": "bn",
            "Bodo": "brx",
            "Dogri": "doi",
            "English": "en",
            "Gujarati": "gu",
            "Hindi": "hi",
            "Kannada": "kn",
            "Konkani": "kok",
            "Maithili": "mai",
            "Malayalam": "ml",
            "Manipuri": "mni",
            "Marathi": "mr",
            "Nepali": "ne",
            "Odia": "or",
            "Punjabi": "pa",  # Unofficially supported
            "Sanskrit": "sa",
            "Santali": "sat",
            "Sindhi": "sd",
            "Tamil": "ta",
            "Telugu": "te",
            "Urdu": "ur"
        }
        
        # Languages with emotion support
        self.emotion_supported = [
            "Assamese", "Bengali", "Bodo", "Dogri", "Kannada",
            "Malayalam", "Marathi", "Sanskrit", "Nepali", "Tamil"
        ]
    
    def text_to_speech(self, text, output_file, voice_description=None, 
                       language=None, emotion=None):
        """
        Generate speech from text
        
        Args:
            text: Text to convert
            output_file: Output audio path
            voice_description: Voice characteristics description
            language: Language name (auto-detected if None)
            emotion: Emotion type (if supported for the language)
        """
        # Default voice description
        if voice_description is None:
            from utils.integrations import get_managed_prompt

            voice_description = get_managed_prompt("indic_parler_voice_description").compile()
        
        # Add emotion if specified and supported
        if emotion and language in self.emotion_supported:
            emotions = ["Command", "Anger", "Narration", "Conversation", 
                       "Disgust", "Fear", "Happy", "Neutral", "News", "Sad", "Surprise"]
            if emotion in emotions:
                voice_description += f" with {emotion.lower()} emotion"
        
        # Tokenize
        description_input_ids = self.description_tokenizer(
            voice_description, return_tensors="pt"
        ).input_ids.to(self.device)
        
        prompt_input_ids = self.tokenizer(
            text, return_tensors="pt"
        ).input_ids.to(self.device)
        
        # Generate
        generation = self.model.generate(
            input_ids=description_input_ids,
            prompt_input_ids=prompt_input_ids
        )
        
        audio_arr = generation.cpu().numpy().squeeze()
        
        # Save
        sf.write(output_file, audio_arr, self.model.config.sampling_rate)
        print(f"✅ Audio saved to: {output_file}")
        print(f"   Language: {language if language else 'Auto-detected'}")
        print(f"   Sample rate: {self.model.config.sampling_rate} Hz")

# Usage examples for all 21 languages
if __name__ == "__main__":
    tts = IndicParlerTTS()
    
    # Hindi with emotion
    tts.text_to_speech(
        text="नमस्ते, आप कैसे हैं?",
        output_file="hindi_happy.wav",
        language="Hindi",
        emotion="Happy"
    )
    
    # Tamil with emotion
    tts.text_to_speech(
        text="வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
        output_file="tamil_narration.wav",
        language="Tamil",
        emotion="Narration"
    )
    
    # Sanskrit (near-perfect quality)
    tts.text_to_speech(
        text="नमस्ते",
        output_file="sanskrit.wav",
        language="Sanskrit"
    )