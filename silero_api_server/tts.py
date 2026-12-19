# V3
import os, re, time
import shutil
import threading
from collections import OrderedDict
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as _xml_escape, quoteattr as _xml_quoteattr
import requests
import torch
import torch.package
import torchaudio
from hashlib import md5
from loguru import logger
from pydub import AudioSegment
from pathlib import Path
import json
from silero_api_server.morph_utils import apply_morphology
from silero_api_server.stress import apply_auto_stress
from silero_api_server.speed import apply_speed

class SileroTtsService:
    """
    Generate TTS wav files using Silero
    """
    def __init__(self, sample_path, model_id="v5_ru.pt", model_cache_size=2, sample_rate=48000) -> None:
        if sample_rate not in (8000, 24000, 48000):
            raise ValueError(
                f"sample_rate must be one of (8000, 24000, 48000), got {sample_rate}"
            )
        self._sample_rate = int(sample_rate)
        self.sample_text = "Удалена библиотека torchvision (так как для TTS она не требуется, а только скачивает лишние мегабайты)."
        self.sample_path = Path(sample_path)
        self.sessions_path = None
        self.current_model = model_id

        # Serialize every access to the model: generation (FastAPI threadpool and
        # Wyoming executor threads) and model loading/switching must not overlap.
        self._lock = threading.Lock()
        # LRU cache of loaded models (model_id -> model)
        self._models = OrderedDict()
        self.model_cache_size = max(1, int(model_cache_size))
        self.model = None

        # Silero works fine on CPU, but use CUDA if available
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(4)
        torchaudio.set_audio_backend("soundfile")

        # Make sure we have the sample path
        if not self.sample_path.exists():
            self.sample_path.mkdir()   

        logger.info(f"TTS Service loaded successfully")

        # Prevent generation failure due to too long input
        self.max_char_length = 600

        # Get language model URLs
        self.langs = self.list_languages()

        # Load model
        self.load_model(model_id)

    @property
    def sample_rate(self):
        return self._sample_rate

    @sample_rate.setter
    def sample_rate(self, value):
        if value not in (8000, 24000, 48000):
            raise ValueError(
                f"sample_rate must be one of (8000, 24000, 48000), got {value}"
            )
        self._sample_rate = int(value)

    def init_sessions_path(self, sessions_path="sessions"):
        self.sessions_path = Path(sessions_path)
        if not self.sessions_path.exists():
            self.sessions_path.mkdir()
    
    def load_model(self, model_id="v5_ru.pt"):
        # Download the model. Default to ru.
        if model_id not in self.langs:
            raise Exception(f"{model_id} not in {list(self.langs.keys())}")

        with self._lock:
            # LRU hit: reuse the already loaded model, no re-import.
            if model_id in self._models:
                self._models.move_to_end(model_id)
                self.model_file = Path(model_id)
                self.current_model = model_id
                self.model = self._models[model_id]
                logger.info(f"Using cached model {model_id}")
                return

            model_url = self.langs[model_id]
            self.model_file = Path(model_id)

            if not Path.is_file(self.model_file):
                logger.warning(f"Downloading Silero {model_id} model...")
                torch.hub.download_url_to_file(model_url,
                                            self.model_file)
                logger.info(f"Model download completed.")

            model = torch.package.PackageImporter(self.model_file).load_pickle("tts_models", "model")
            model.to(self.device)

            self._models[model_id] = model
            self.current_model = model_id
            self.model = model

            # Evict least-recently-used models beyond the cache capacity.
            evicted = False
            while len(self._models) > self.model_cache_size:
                for old_id in list(self._models.keys()):
                    if old_id == self.current_model:
                        continue
                    del self._models[old_id]
                    evicted = True
                    break
                else:
                    break
            if evicted:
                if hasattr(torch.cuda, "is_available") and torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def generate(self, speaker, text, session="", ssml=False, speed=1.0):
        with self._lock:
            return self._generate(speaker, text, session, ssml=ssml, speed=speed)

    def _generate(self, speaker, text, session="", ssml=False, speed=1.0):
        import tempfile

        # Validate speaker
        if speaker not in self.model.speakers:
            raise ValueError(f"Speaker '{speaker}' not available. Available: {list(self.model.speakers)}")

        temp_dir = tempfile.mkdtemp()
        output_path = Path(temp_dir) / "output.wav"

        if ssml:
            self.generate_ssml(speaker, text, temp_dir, output_path)
        else:
            self._generate_plain(speaker, text, temp_dir, output_path)

        # Apply speed (tempo) adjustment via ffmpeg atempo to the generated
        # speech BEFORE the 200ms silence prepend and any format conversion
        # (issue #2). speed=1.0/None is a no-op (ffmpeg not invoked).
        audio = AudioSegment.from_wav(str(output_path))
        audio = apply_speed(audio, speed)
        # Prepend 200ms silence to prevent audio clipping on playback devices
        audio = AudioSegment.silent(200, frame_rate=self.sample_rate) + audio
        audio.export(str(output_path), format="wav")

        if session:
            self.save_session_audio(output_path, session, speaker)
        return output_path

    def generate_ssml(self, speaker, ssml_text, temp_dir, output_path):
        """Generate wav from SSML markup (no morphology step)."""
        if len(ssml_text) > self.max_char_length:
            chunks = self.split_ssml(ssml_text)
        else:
            chunks = [self.wrap_ssml(ssml_text)]

        combined_wav = None
        for idx, chunk in enumerate(chunks):
            # Always pass an explicit audio_path: model default is test.wav in CWD
            chunk_path = Path(temp_dir) / f"chunk_{idx}.wav"
            self.model.save_wav(
                ssml_text=chunk,
                speaker=speaker,
                sample_rate=self.sample_rate,
                audio_path=str(chunk_path),
            )
            if not chunk_path.exists():
                raise RuntimeError("Model did not produce audio for SSML chunk")
            segment = AudioSegment.from_wav(str(chunk_path))
            if combined_wav is None:
                combined_wav = segment
            else:
                combined_wav = combined_wav + AudioSegment.silent(500) + segment
            chunk_path.unlink()

        combined_wav.export(str(output_path), format="wav")

    def wrap_ssml(self, ssml_text: str) -> str:
        """Return text wrapped in a single balanced <speak>...</speak> root."""
        text = ssml_text.strip()
        inner = self._ssml_inner(text)
        return f"<speak>{inner}</speak>"

    _SPEAK_ROOT_RE = re.compile(r"^<speak(?=[\s/>])[^>]*>(.*)</speak>$", re.S | re.I)

    def _ssml_inner(self, text: str) -> str:
        match = self._SPEAK_ROOT_RE.match(text)
        return match.group(1) if match else text

    @staticmethod
    def _tag_name(elem) -> str:
        if not isinstance(elem.tag, str):
            return ""
        return elem.tag.rsplit("}", 1)[-1].lower()

    def _render_balanced(self, pieces, open_containers) -> str:
        """Serialize pieces wrapped in reopened ancestor containers + <speak>.

        Attributes are re-quoted with quoteattr and text is already escaped by
        the caller, so the produced chunk is always well-formed XML.
        """
        out = []
        for tag in open_containers:
            attrs = "".join(f" {k}={_xml_quoteattr(str(v))}" for k, v in tag.attrib.items())
            out.append(f"<{tag.tag}{attrs}>")
        out.extend(pieces)
        for tag in reversed(open_containers):
            out.append(f"</{tag.tag}>")
        return "<speak>" + "".join(out) + "</speak>"

    def _serialize_leaf(self, elem) -> str:
        """Serialize an element keeping its tail, with valid XML escaping."""
        rendered = ET.tostring(elem, encoding="unicode")
        if elem.tail:
            rendered += _xml_escape(elem.tail)
        return rendered

    def _walk_ssml(self, root, ancestors, out, state):
        """Walk the SSML tree, emitting segments at sentence boundaries."""
        if root.text and root.text.strip():
            # ET yields decoded text; re-escape so '&'/'<' stay valid XML.
            out.append((_xml_escape(root.text), list(ancestors), False))
        for child in list(root):
            name = self._tag_name(child)
            if name in ("s", "p"):
                state["boundary"] = True
                out.append((self._serialize_leaf(child), list(ancestors), True))
            elif len(child) == 0:
                out.append((self._serialize_leaf(child), list(ancestors), False))
            else:
                self._walk_ssml(child, ancestors + [child], out, state)
                if child.tail and child.tail.strip():
                    out.append((_xml_escape(child.tail), list(ancestors), False))

    def split_ssml(self, ssml_text: str) -> list[str]:
        """Split long SSML into balanced <speak> chunks on closed </s>/</p> only."""
        text = ssml_text.strip()
        try:
            root = ET.fromstring(text)
        except ET.ParseError as exc:
            raise ValueError(f"invalid SSML markup: {exc}")

        root_name = self._tag_name(root)
        if root_name == "speak":
            inner_root = root
        else:
            inner_root = ET.Element("speak")
            inner_root.append(root)

        state = {"boundary": False}
        segments = []
        self._walk_ssml(inner_root, [], segments, state)
        found_boundary = state["boundary"]

        if not found_boundary or not segments:
            raise ValueError(
                f"SSML text longer than {self.max_char_length} characters has no "
                "sentence boundaries: use <s> sentences"
            )

        chunks = []
        current_pieces = []
        current_anc = []
        current_len = 0
        for rendered, anc, _ in segments:
            overhead = 16 + 34 * len(anc)
            if current_pieces and (anc != current_anc):
                chunks.append(self._render_balanced(current_pieces, current_anc))
                current_pieces, current_anc = [], []
                current_len = 0
            if current_pieces and current_len + overhead + len(rendered) > self.max_char_length:
                chunks.append(self._render_balanced(current_pieces, current_anc))
                current_pieces, current_anc = [], []
                current_len = 0
            if not current_anc:
                current_anc = list(anc)
            current_pieces.append(rendered)
            current_len += len(rendered)
        if current_pieces:
            chunks.append(self._render_balanced(current_pieces, current_anc))
        return chunks
    def _generate_plain(self, speaker, text, temp_dir, output_path):
        import tempfile
        # Apply morphology and transliteration for Russian and Ukrainian
        lang_code = None
        if "_ru" in self.current_model:
            lang_code = "ru"
        elif "_ua" in self.current_model or "_uk" in self.current_model:
            lang_code = "uk"

        if lang_code:
            logger.debug(f"Applying morphology ({lang_code}) to: {text}")
            text = apply_morphology(text, lang_code)
            logger.debug(f"Morphed text: {text}")

            # Auto stress placement for Russian (issue #4). Words with a manual
            # '+' marker (Silero native syntax) are passed through untouched;
            # STRESS_LIB=off disables the feature without a rebuild.
            if lang_code == "ru":
                stressed_text = apply_auto_stress(text)
                if stressed_text != text:
                    logger.debug(f"Auto-stressed text: {stressed_text}")
                    text = stressed_text

        if len(text) > self.max_char_length:
            # Handle long text input
            text_chunks = self.split_text(text)
            combined_wav = AudioSegment.empty()

            for chunk in text_chunks:
                # save_wav returns the path to the generated file
                generated_path = self.model.save_wav(text=chunk, speaker=speaker, sample_rate=self.sample_rate)
                # Keep intermediate artifacts inside our temp_dir rather than CWD
                generated_path = Path(shutil.move(generated_path, Path(temp_dir) / Path(generated_path).name))
                combined_wav += AudioSegment.silent(500) # Insert 500ms pause
                combined_wav += AudioSegment.from_file(generated_path)
                # Clean up generated file
                Path(generated_path).unlink()

            combined_wav.export(output_path, format="wav")
        else:
            # save_wav returns the path to the generated file
            generated_path = self.model.save_wav(text=text, speaker=speaker, sample_rate=self.sample_rate)
            # Move to temp dir for cleanup
            shutil.move(generated_path, output_path)

    def split_text(self, text:str) -> list[str]:
        # Split text into chunks less than self.max_char_length
        chunk_list = []
        chunk_str = ""

        for word in text.split(' '):
            word = word.replace('\n',' ') + " "
            if len(chunk_str + word) > self.max_char_length:
                chunk_list.append(chunk_str)
                chunk_str = ""
            chunk_str += word
        
        # Add the last chunk
        if len(chunk_str) > 0:
            chunk_list.append(chunk_str)

        return chunk_list


    def combine_audio(self, audio_segments):
        combined_audio = AudioSegment.from_mono_audiosegments(audio_segments)
        return combined_audio

    def save_session_audio(self, audio_path:Path, session:Path, speaker):
        if not self.sessions_path:
            raise Exception(r"Session not initialized. Call /tts/init_session with {'path':'desired\session\path'}")
        session_path = self.sessions_path.joinpath(session)
        if not session_path.exists():
            session_path.mkdir()
        dst = session_path.joinpath(f"tts_{session}_{int(time.time())}_{speaker}_.wav")
        shutil.copy(audio_path, dst)

    def get_speakers(self):
        "List different speakers in model"
        with self._lock:
            return self.model.speakers

    def generate_samples(self):
        "Remove current samples and generate new ones for all speakers."
        with self._lock:
            logger.warning("Removing current samples")
            for file in self.sample_path.iterdir():
                os.remove(self.sample_path.joinpath(file))

            logger.info("Creating new samples. This should take a minute...")
            for speaker in self.model.speakers: 
                sample_name = Path(self.sample_path.joinpath(f"{speaker}.wav"))
                if sample_name.exists():
                    continue
                audio = Path(self.model.save_wav(text=self.sample_text,speaker=speaker,sample_rate=self.sample_rate))
                audio.rename(self.sample_path.joinpath(sample_name))
            logger.info("New samples created")

    def update_sample_text(self,text: str):
        "Update the text used to generate samples"
        if not text: return
        self.sample_text = text
        logger.info(f"Sample text updated to {self.sample_text}")  

    def list_languages(self):
        'Grab all v3 model links from https://models.silero.ai/models/tts'
        lang_file = Path('langs.json')
        if lang_file.exists():
            with lang_file.open('r') as fh:
                logger.info('Loading cached language index')
                return json.load(fh)
        logger.info('Loading remote language index')
        lang_base_url = 'https://models.silero.ai/models/tts'
        lang_urls = {}

        def _cached_langs():
            if lang_file.exists():
                with lang_file.open('r') as fh:
                    logger.info('Falling back to cached language index')
                    return json.load(fh)
            return None

        try:
            # Parse initial web directory for languages
            response = requests.get(lang_base_url, timeout=10)
            if not response.ok:
                raise RuntimeError(
                    f"Failed to get languages: {response.status_code}"
                )
            langs = [lang.split('/')[0] for lang in response.text.split('<a href="')][1:]

            # Enter each web directory and grab vX model file links
            for lang in langs:
                response = requests.get(f"{lang_base_url}/{lang}", timeout=10)
                if not response.ok:
                    raise RuntimeError(
                        f"Failed to get languages: {response.status_code}"
                    )
                lang_files = [f.split('"')[0] for f in response.text.split('<a href="')][1:]

                # If a valid v3/v4/v5 file, add to list
                for remote_file in lang_files:
                    if remote_file.startswith(('v3', 'v4', 'v5')):
                        lang_urls[remote_file]=f"{lang_base_url}/{lang}/{remote_file}"
        except Exception as exc:
            cached = _cached_langs()
            if cached is not None:
                logger.warning(f"Failed to fetch language index ({exc}); using cache")
                return cached
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"Failed to get languages: {exc}") from exc
        with open('langs.json','w') as fh:
            json.dump(lang_urls,fh)
        return lang_urls

    def cleanup(self, audio_path) -> None:
        "Remove the temporary directory that owns generated audio (never raises)."
        try:
            shutil.rmtree(Path(audio_path).parent, ignore_errors=True)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"Failed to cleanup temp dir for {audio_path}: {exc}")
