from TTS.api import TTS
from utils.common_util import INDIAN_LANGUAGES_LIST

class TextToVoice:
    def __init__(self):
        # Coqui TTS model selection for Indian languages (best available open models)
        self.language_models = {
            # XTTS v2 supports Hindi natively - best quality for Hindi
            "Hindi": "tts_models/multilingual/multi-dataset/xtts_v2",
            
            # English - high quality native model
            "English": "tts_models/en/ljspeech/tacotron2-DDC",
            
            # For other Indian languages, XTTS v2 is the best multilingual option
            # It supports 17 languages including Hindi, though other Indic languages
            # would require voice cloning with a reference audio
            "Bengali": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Marathi": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Telugu": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Tamil": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Gujarati": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Urdu": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Kannada": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Odia": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Malayalam": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Punjabi": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Assamese": "tts_models/multilingual/multi-dataset/xtts_v2"
        }

    def text_to_voice(self, text, lang, gender=None, output_file="output.wav", reference_audio=None):
        """
        Convert text to speech for supported languages and gender.
        Args:
            text (str): Text to convert.
            lang (str): Language name (must be in INDIAN_LANGUAGES_LIST).
            gender (str): "male" or "female" (default: "male").
            output_file (str): Output wav file path.
            reference_audio (str): Path to reference audio file for voice cloning (optional).
        Returns:
            output_file (str): Path to the generated wav file.
        """
        if lang not in INDIAN_LANGUAGES_LIST:
            raise ValueError(f"Language '{lang}' not supported. Supported: {INDIAN_LANGUAGES_LIST}")
        model_name = self.language_models.get(lang)
        if not model_name:
            raise ValueError(f"No Coqui TTS model available for language: {lang}")

        tts = TTS(model_name)

        # Default gender is male if not provided
        gender = gender or "male"

        speakers = tts.speakers if hasattr(tts, "speakers") else []
        selected_speaker = None

        # If reference audio is provided, use voice cloning
        if reference_audio:
            tts.tts_to_file(
                text=text,
                file_path=output_file,
                speaker_wav=reference_audio
            )
            return output_file

        # Try to select speaker by gender if possible
        if speakers:
            for speaker in speakers:
                if gender.lower() in speaker.lower():
                    selected_speaker = speaker
                    break
            if not selected_speaker:
                selected_speaker = speakers[0]

        tts.tts_to_file(
            text=text,
            speaker=selected_speaker,
            file_path=output_file
        )
        return output_file

if __name__ == "__main__":
    ttv = TextToVoice()
    sample_text = "Namaskaram elagunnaru meru?"
    sample_lang = "Telugu"
    sample_gender = None  # Not provided, defaults to male
    output_path = "sample_telugu.wav"
    # If you want to use voice cloning, provide reference_audio="path_to_audio.wav"
    print(f"Converting text to voice in {sample_lang} (default gender: male)...")
    result_file = ttv.text_to_voice(sample_text, sample_lang, sample_gender, output_path)
    print(f"Audio saved to: {result_file}")