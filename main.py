import asyncio
import concurrent.futures
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
import pygame
import sounddevice as sd
import uvicorn
import whisper
import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


class TrackMetadata(BaseModel):
    id: str
    title: str
    filename: str
    bpm: int
    duration_seconds: int
    description: str


class TrackRecommendation(BaseModel):
    summary: str
    track_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class GameContext(BaseModel):
    """Game context information provided by the user."""

    setting: str = ""
    notes: str = ""


class SystemConfig(BaseModel):
    update_frequency: int = 5  # seconds
    debounce_time: int = 30  # seconds
    context_window: int = 120  # seconds (2 minutes)
    crossfade_duration: float = 2.0  # seconds
    llm_endpoint: str = "http://localhost:11434/v1/chat/completions"
    llm_model: str = "llama3.2"
    silence_threshold: float = 0.01  # RMS threshold for silence detection
    min_speech_duration: float = (
        1.0  # Minimum seconds of non-silence before transcribing
    )


class GameState:
    def __init__(self):
        self.config = SystemConfig()
        self.game_context = GameContext()
        self.tracks: dict[str, TrackMetadata] = {}
        self.transcript_buffer = deque(maxlen=1000)  # (timestamp, text) tuples
        self.current_track_id: str | None = None
        self.last_track_change = 0.0
        self.is_recording = False
        self.whisper_model: whisper.Whisper | None = None
        self.websocket: WebSocket | None = None
        self.last_processed_transcript_length = 0

    def load_tracks(self, yaml_path: str):
        with open(yaml_path, "r") as f:
            tracks_data = yaml.safe_load(f)
        self.tracks = {t["id"]: TrackMetadata(**t) for t in tracks_data["tracks"]}

    def get_recent_transcript(self) -> str:
        cutoff = time.time() - self.config.context_window
        recent = [(ts, text) for ts, text in self.transcript_buffer if ts > cutoff]
        return " ".join([text for _, text in recent])


state = GameState()


class AudioPlayer:
    def __init__(self):
        # Optimized settings for audio playback - larger buffer reduces stuttering
        # Supports MP3 and FLAC formats through pygame's SDL2_mixer backend
        pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=2048)
        pygame.mixer.init()
        self.current_sound = None
        self.current_track_id = None
        self.fade_task = None
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self.supported_formats = [".mp3", ".flac"]

    async def load_sound_async(self, filename: str):
        """Load a sound file asynchronously to prevent blocking."""
        # Validate file exists and has supported format
        path = Path(filename)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {filename}")

        if path.suffix.lower() not in self.supported_formats:
            raise ValueError(
                f"Unsupported audio format: {path.suffix}. Supported formats: {', '.join(self.supported_formats)}"
            )

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, pygame.mixer.Sound, filename)

    async def crossfade_to(self, track_id: str, duration: float = 2.0):
        if self.fade_task:
            self.fade_task.cancel()

        track = state.tracks[track_id]
        try:
            # Load asynchronously to prevent stuttering
            new_sound = await self.load_sound_async(track.filename)
        except (FileNotFoundError, ValueError) as e:
            print(f"Error loading track {track_id}: {e}")
            if state.websocket:
                await state.websocket.send_json(
                    {"type": "error", "message": f"Failed to load track: {str(e)}"}
                )
            return

        if self.current_sound and pygame.mixer.get_busy():
            # Crossfade
            steps = int(duration * 20)  # 20 updates per second
            for i in range(steps):
                old_vol = 1.0 - (i / steps)
                new_vol = i / steps
                if self.current_sound:
                    self.current_sound.set_volume(old_vol)
                new_sound.set_volume(new_vol)
                if i == 0:
                    new_sound.play(-1)  # Loop forever
                await asyncio.sleep(duration / steps)
            if self.current_sound:
                self.current_sound.stop()
        else:
            # Just start playing
            new_sound.set_volume(1.0)
            new_sound.play(-1)

        self.current_sound = new_sound
        self.current_track_id = track_id
        state.current_track_id = track_id

    async def stop_playback(self, fade_duration: float = 1.0):
        """Stop the currently playing track with an optional fade out."""
        if self.current_sound and pygame.mixer.get_busy():
            if fade_duration > 0:
                # Fade out
                steps = int(fade_duration * 20)  # 20 updates per second
                for i in range(steps):
                    vol = 1.0 - (i / steps)
                    self.current_sound.set_volume(vol)
                    await asyncio.sleep(fade_duration / steps)

            self.current_sound.stop()
            self.current_sound = None
            self.current_track_id = None
            state.current_track_id = None
            print("Playback stopped")


audio_player = AudioPlayer()


class AudioTranscriber:
    def __init__(self):
        self.is_recording = False
        self.audio_queue = None
        self.loop = None

    def audio_callback(self, indata, frames, time_info, status):
        aq = self.audio_queue
        if self.is_recording and self.loop and aq is not None:
            # Use thread-safe method to put data into async queue
            self.loop.call_soon_threadsafe(
                lambda: asyncio.create_task(aq.put(indata.copy()))
            )

    async def start_recording(self):
        if not state.whisper_model:
            state.whisper_model = whisper.load_model("base")

        # Set up async queue and event loop reference
        self.audio_queue = asyncio.Queue()
        self.loop = asyncio.get_running_loop()

        self.is_recording = True
        state.is_recording = True

        # Start audio stream
        stream = sd.InputStream(
            samplerate=16000,
            channels=1,
            callback=self.audio_callback,
            blocksize=int(16000 * 0.5),  # 0.5 second chunks
        )
        stream.start()

        # Process audio chunks
        audio_buffer = []
        last_transcription = time.time()
        speech_detected_time = None

        try:
            while self.is_recording:
                try:
                    chunk = await asyncio.wait_for(self.audio_queue.get(), timeout=0.1)

                    # Calculate RMS (Root Mean Square) energy level for silence detection
                    rms = np.sqrt(np.mean(chunk.flatten() ** 2))

                    # Check if this chunk contains speech (above threshold)
                    if rms > state.config.silence_threshold:
                        if speech_detected_time is None:
                            speech_detected_time = time.time()
                        audio_buffer.append(chunk)
                    else:
                        # If we had speech but now silence, reset speech detection
                        if speech_detected_time is not None and len(audio_buffer) > 0:
                            speech_detected_time = None
                        # Don't add silent chunks to buffer
                        continue

                    # Transcribe every 5 seconds of audio, but only if we have sufficient speech
                    if time.time() - last_transcription >= 5:
                        if (
                            audio_buffer
                            and speech_detected_time is not None
                            and time.time() - speech_detected_time
                            >= state.config.min_speech_duration
                        ):

                            audio_data = np.concatenate(audio_buffer)
                            audio_buffer = []
                            speech_detected_time = None

                            assert (
                                state.whisper_model is not None
                            ), "Whisper model is not initialized"
                            result = state.whisper_model.transcribe(
                                audio_data.flatten(), language="en", fp16=False
                            )

                            if result[
                                "text"
                            ].strip():  # pyright: ignore [reportAttributeAccessIssue]
                                timestamp = time.time()
                                state.transcript_buffer.append(
                                    (timestamp, result["text"])
                                )

                                # Send to websocket
                                if state.websocket:
                                    await state.websocket.send_json(
                                        {
                                            "type": "transcript",
                                            "text": result["text"],
                                            "timestamp": timestamp,
                                        }
                                    )
                        else:
                            # Clear buffer if not enough speech detected
                            audio_buffer = []
                            speech_detected_time = None

                        last_transcription = time.time()

                except asyncio.TimeoutError:
                    continue

        finally:
            stream.stop()
            stream.close()

    def stop_recording(self):
        self.is_recording = False
        state.is_recording = False
        self.audio_queue = None
        self.loop = None


transcriber = AudioTranscriber()


# LLM Integration
async def get_track_recommendation(
    transcript: str, context: GameContext
) -> TrackRecommendation | None:
    prompt = f"""# Instructions
You are a music director for a tabletop RPG session.
Based on the recent game transcript, recommend the best music track.

Game Setting: {context.setting}
Additional Notes: {context.notes}

Recent Audio Transcript:
{transcript}

Available Tracks:
"""
    for track in state.tracks.values():
        prompt += f"\nID: {track.id}\nTitle: {track.title}\nBPM: {track.bpm}\nDescription: {track.description}\n"

    prompt += """\nRespond with a JSON object containing:
        `summary` (brief description of what's happening),
        `track_id` (the ID of the recommended track),
        `confidence` (0-1),
        and `reasoning` (why this track)."""

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                state.config.llm_endpoint,
                json={
                    "model": state.config.llm_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.6,
                    "response_format": {"type": "json_object"}, # Force response to be valid JSON
                },
                timeout=30.0,
            )

            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                data = json.loads(content)
                return TrackRecommendation(**data)
            else:
                print(f"LLM ERROR: Bad status code: {response.status_code}")
                print(f"Response body: {response.text[:500]}")
                return None
    except Exception as e:
        print(f"LLM ERROR: Exception occurred: {e}")
        import traceback

        print(f"Traceback: {traceback.format_exc()}")
        return None


# Background task for music updates
async def music_director_loop():
    while True:
        try:
            if state.is_recording and state.tracks:
                transcript = state.get_recent_transcript()
                current_transcript_length = len(transcript)

                # Only process if there's new text in the transcript
                if (
                    transcript
                    and current_transcript_length
                    > state.last_processed_transcript_length
                ):
                    recommendation = await get_track_recommendation(
                        transcript, state.game_context
                    )

                    # Update the last processed length
                    state.last_processed_transcript_length = current_transcript_length

                    if recommendation:
                        print(
                            f"Got recommendation: {recommendation.track_id} with confidence {recommendation.confidence}"
                        )
                        # Send recommendation to websocket
                        if state.websocket:
                            await state.websocket.send_json(
                                {
                                    "type": "recommendation",
                                    "data": recommendation.model_dump(),
                                }
                            )

                        # Check debounce
                        time_since_change = time.time() - state.last_track_change
                        if (
                            recommendation.track_id != state.current_track_id
                            and time_since_change >= state.config.debounce_time
                        ):

                            print(f"Changing track to: {recommendation.track_id}")
                            await audio_player.crossfade_to(
                                recommendation.track_id, state.config.crossfade_duration
                            )
                            state.last_track_change = time.time()

                            if state.websocket:
                                await state.websocket.send_json(
                                    {
                                        "type": "track_change",
                                        "track_id": recommendation.track_id,
                                    }
                                )
                    else:
                        print("No recommendation received from LLM")

            await asyncio.sleep(state.config.update_frequency)

        except Exception as e:
            print(f"Error: {e}")
            import traceback

            print(f"Traceback: {traceback.format_exc()}")
            await asyncio.sleep(1)


# FastAPI app
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()

    # Override config with environment variables if present
    if (endpoint := os.getenv("LLM_ENDPOINT")) is not None:
        state.config.llm_endpoint = endpoint
    if (model := os.getenv("LLM_MODEL")) is not None:
        state.config.llm_model = model

    asyncio.create_task(music_director_loop())
    print("Started music director loop")
    yield
    # Shutdown
    transcriber.stop_recording()


app = FastAPI(lifespan=lifespan)


# API endpoints
@app.get("/")
async def read_root():
    return HTMLResponse(open("index.html").read())


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    state.websocket = websocket

    # Send notification about FLAC support when client connects
    await websocket.send_json(
        {
            "type": "notification",
            "message": f"Audio player supports formats: {', '.join(audio_player.supported_formats)}",
            "level": "info",
            "duration": 5000,
        }
    )

    try:
        while True:
            data = await websocket.receive_json()

            if data["type"] == "start_recording":
                if not transcriber.is_recording:
                    try:
                        asyncio.create_task(transcriber.start_recording())
                    except Exception as e:
                        print(f"Recording error: {e}")
                        await websocket.send_json(
                            {
                                "type": "error",
                                "message": f"Failed to start recording: {str(e)}",
                            }
                        )

            elif data["type"] == "stop_recording":
                transcriber.stop_recording()
                # Reset the last processed transcript length when stopping recording
                state.last_processed_transcript_length = 0

            elif data["type"] == "update_config":
                state.config = SystemConfig(**data["config"])

            elif data["type"] == "update_context":
                state.game_context = GameContext(**data["context"])
                # Reset the last processed transcript length when context changes
                state.last_processed_transcript_length = 0

            elif data["type"] == "manual_track":
                track_id = data["track_id"]
                if track_id in state.tracks:
                    try:
                        await audio_player.crossfade_to(track_id)
                        state.last_track_change = time.time()
                    except Exception as e:
                        print(f"Track playback error: {e}")
                        await websocket.send_json(
                            {
                                "type": "error",
                                "message": f"Failed to play track: {str(e)}",
                            }
                        )
                else:
                    await websocket.send_json(
                        {"type": "error", "message": f"Track ID '{track_id}' not found"}
                    )

            elif data["type"] == "stop_playback":
                try:
                    await audio_player.stop_playback()
                    state.last_track_change = time.time()
                    if state.websocket:
                        await websocket.send_json(
                            {"type": "track_change", "track_id": None}
                        )
                except Exception as e:
                    print(f"Stop playback error: {e}")
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": f"Failed to stop playback: {str(e)}",
                        }
                    )

    except Exception as e:
        print(f"WebSocket error: {e}")
        try:
            await websocket.send_json(
                {"type": "error", "message": f"WebSocket error: {str(e)}"}
            )
        except:
            pass  # Connection might be closed already
    finally:
        state.websocket = None


@app.get("/api/config")
async def get_config():
    return state.config.model_dump()


@app.get("/api/tracks")
async def get_tracks():
    return {"tracks": [t.model_dump() for t in state.tracks.values()]}


@app.get("/api/status")
async def get_status():
    return {
        "is_recording": state.is_recording,
        "current_track_id": state.current_track_id,
        "transcript_length": len(state.transcript_buffer),
        "supported_formats": audio_player.supported_formats,
    }


# Load tracks on startup
if Path("tracks.yaml").exists():
    try:
        state.load_tracks("tracks.yaml")
    except Exception as e:
        print(f"Error loading tracks: {e}")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=6969)
