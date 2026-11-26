"""Speaking lines with the ElevenLabs text-to-speech API, and keeping every clip it returns.

Each clip is saved under a key made from everything that shapes its sound (voice, model,
settings, seed and text), so a line is paid for once: change any of those and only the lines
it touches are recorded again.
"""

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from moe_spam.errors import MoeSpamError

API_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
KEY_VARIABLE = "TTS_API_KEY"
SERVICE = "text-to-speech service"  # how messages to the user name the API
DEFAULT_VOICE = "TX3LPaxmHKxFdv7VOQHJ"
DEFAULT_MODEL = "eleven_multilingual_v2"
SPEEDS = (0.7, 1.2)  # the speaking speeds the API accepts; 1 is the voice's own pace
TIMEOUT = 60  # seconds to wait for one clip


@dataclass(frozen=True)
class Voice:
    """How the lines are spoken.

    Attributes:
        voice_id: The ElevenLabs voice.
        model_id: The text-to-speech model.
        speed: Speaking speed, within ``SPEEDS``.
        stability: How even the delivery is, 0 to 1.
        similarity: How closely the voice keeps to its original speaker, 0 to 1.
        seed: Fixes the model's sampling, so the same request gives the same audio.
        output_format: The audio format, sample rate and bitrate returned.
    """

    voice_id: str = DEFAULT_VOICE
    model_id: str = DEFAULT_MODEL
    speed: float = 1.0
    stability: float = 0.5
    similarity: float = 0.75
    seed: int = 7
    output_format: str = "mp3_44100_128"

    def __post_init__(self):
        """Checks the settings.

        Raises:
            ValueError: If the speed is outside ``SPEEDS`` or a 0-to-1 setting is not.
        """
        low, high = SPEEDS
        if not low <= self.speed <= high:
            raise ValueError(f"speed must be from {low} to {high}, got {self.speed}")
        for name in ("stability", "similarity"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be from 0 to 1, got {getattr(self, name)}")

    @property
    def extension(self):
        """The clip files' extension: ``mp3`` for ``mp3_44100_128``."""
        return self.output_format.split("_")[0]

    def request(self, text):
        """Returns the JSON body that asks for ``text`` in this voice."""
        return {"text": text, "model_id": self.model_id, "seed": self.seed,
                "voice_settings": {"stability": self.stability,
                                   "similarity_boost": self.similarity, "style": 0.0,
                                   "use_speaker_boost": True, "speed": self.speed}}

    def key(self, text):
        """Returns a name for the clip of ``text``, the same exactly when the request is."""
        payload = {"voice_id": self.voice_id, "output_format": self.output_format,
                   **self.request(text)}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


class ElevenLabs:
    """The text-to-speech endpoint.

    Attributes:
        api_key: The account's API key.
    """

    def __init__(self, api_key, opener=urllib.request.urlopen, timeout=TIMEOUT):
        """Creates the client; ``opener`` sends the request (``urlopen``, or a test double)."""
        self.api_key = api_key
        self._opener = opener
        self._timeout = timeout

    @classmethod
    def from_environment(cls, environ=None):
        """Returns a client with the key in ``TTS_API_KEY``.

        Raises:
            MoeSpamError: If the variable is not set.
        """
        environ = os.environ if environ is None else environ
        key = environ.get(KEY_VARIABLE, "").strip()
        if not key:
            raise MoeSpamError(f"set {KEY_VARIABLE} to your text-to-speech API key, for example "
                               f"with `export {KEY_VARIABLE}=...` in ~/.zshrc")
        return cls(key)

    def speak(self, voice, text):
        """Returns the audio of ``text`` spoken in ``voice``, as the bytes of one file.

        Raises:
            MoeSpamError: If the API refuses the request or cannot be reached.
        """
        query = urllib.parse.urlencode({"output_format": voice.output_format})
        url = API_URL.format(voice_id=urllib.parse.quote(voice.voice_id, safe=""))
        request = urllib.request.Request(
            f"{url}?{query}", data=json.dumps(voice.request(text)).encode(), method="POST",
            headers={"xi-api-key": self.api_key, "Content-Type": "application/json",
                     "Accept": "audio/*"})
        try:
            with self._opener(request, timeout=self._timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            raise MoeSpamError(_refusal(error)) from error
        except urllib.error.URLError as error:
            raise MoeSpamError(f"could not reach the {SERVICE}: {error.reason}") from error


def _refusal(error):
    """Says why the API refused a request, in its own words where it gave any."""
    if error.code == 401:
        return f"the {SERVICE} refused the API key ({_detail(error)}): check {KEY_VARIABLE}"
    return f"the {SERVICE} answered {error.code}: {_detail(error)}"


def _detail(error):
    """The ``detail`` message of an API error's JSON body, or the HTTP reason without one."""
    try:
        detail = json.loads(error.read()).get("detail", "")
    except (ValueError, AttributeError):
        return str(error.reason)
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("status") or ""
    return str(detail) or str(error.reason)


class ClipCache:
    """Every clip recorded so far, one file per request; the API is asked only for new ones.

    Attributes:
        folder: Where the clips are kept.
        spent: Characters this cache has sent to the API, which is what ElevenLabs bills.
    """

    def __init__(self, folder, client_factory=ElevenLabs.from_environment):
        """Creates the cache; the client is made only when a clip has to be recorded."""
        self.folder = Path(folder)
        self.spent = 0
        self._client_factory = client_factory
        self._client = None

    def path(self, voice, text):
        """Returns where the clip of ``text`` in ``voice`` is kept."""
        return self.folder / f"{voice.key(text)}.{voice.extension}"

    def has(self, voice, text):
        """Says whether the clip is already recorded."""
        return self.path(voice, text).is_file()

    def clip(self, voice, text):
        """Returns the clip's file, recording it first if it is not there yet."""
        path = self.path(voice, text)
        if path.is_file():
            return path
        if self._client is None:
            self._client = self._client_factory()
        audio = self._client.speak(voice, text)
        self.folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")  # a failed write leaves no clip behind
        partial.write_bytes(audio)
        partial.replace(path)
        self.spent += len(text)
        return path
