#!/usr/bin/env python3
"""
Voice Agent Client - Runs on Windows Laptop
Captures mic input, sends to GPU server, plays response
"""

import os
import sys
import time
import requests
import numpy as np
from pathlib import Path
from io import BytesIO
import threading
import queue

# Audio
import sounddevice as sd
import soundfile as sf

# UI
from rich.console import Console
from rich.table import Table
import click

console = Console()

# Configuration
DEFAULT_SERVER = "http://194.44.3.113:8000"  # Update with your Vast.ai IP
SAMPLE_RATE = 16000
DURATION = 5  # seconds to record

# Audio queues for non-blocking I/O
audio_queue = queue.Queue()


class VoiceAgentClient:
    """Client for voice agent GPU server."""
    
    def __init__(self, server_url=DEFAULT_SERVER):
        self.server_url = server_url
        self.session = requests.Session()
        
        # Verify connection
        self._verify_connection()
    
    def _verify_connection(self):
        """Check if server is reachable."""
        try:
            console.print("[cyan]Checking server connection...[/cyan]")
            response = self.session.get(f"{self.server_url}/health", timeout=5)
            response.raise_for_status()
            
            health = response.json()
            console.print("[green]✅ Server connected![/green]")
            console.print(f"   GPU: {health.get('gpu_name', 'CPU')}")
            console.print(f"   Models loaded: {health.get('models_loaded')}")
            
        except Exception as e:
            console.print(f"[red]❌ Cannot connect to server: {e}[/red]")
            console.print(f"   Make sure server is running at: {self.server_url}")
            sys.exit(1)
    
    def get_server_info(self):
        """Get server configuration."""
        try:
            response = self.session.get(f"{self.server_url}/info")
            return response.json()
        except Exception as e:
            console.print(f"[red]Error getting info: {e}[/red]")
            return None
    
    def record_audio(self, duration=DURATION):
        """Record audio from microphone."""
        try:
            console.print(f"🎙️  Recording for {duration} seconds...", style="cyan")
            console.print("   (Speak clearly into your microphone)")
            
            # Record with visual feedback
            with console.status("[bold cyan]Recording...[/bold cyan]", spinner="dots"):
                audio = sd.rec(int(duration * SAMPLE_RATE), 
                              samplerate=SAMPLE_RATE, 
                              channels=1, 
                              dtype='float32')
                sd.wait()
            
            console.print("[green]✅ Recording complete[/green]")
            return audio.flatten()
        
        except Exception as e:
            console.print(f"[red]Error recording audio: {e}[/red]")
            return None
    
    def send_audio(self, audio_data):
        """Send audio to server for processing."""
        try:
            # Convert to WAV bytes
            wav_buffer = BytesIO()
            sf.write(wav_buffer, audio_data, SAMPLE_RATE, format='WAV')
            wav_buffer.seek(0)
            
            # Upload
            console.print("[cyan]📤 Sending audio to GPU...[/cyan]")
            
            files = {'file': ('audio.wav', wav_buffer, 'audio/wav')}
            start_time = time.time()
            
            response = self.session.post(
                f"{self.server_url}/process_audio",
                files=files,
                timeout=30
            )
            
            elapsed = time.time() - start_time
            response.raise_for_status()
            
            result = response.json()
            
            console.print(f"[green]✅ Processing complete ({elapsed:.2f}s)[/green]")
            return result
        
        except Exception as e:
            console.print(f"[red]❌ Error sending audio: {e}[/red]")
            return None
    
    def send_text(self, text):
        """Send text to server for processing."""
        try:
            console.print("[cyan]📤 Sending text to GPU...[/cyan]")
            
            start_time = time.time()
            
            response = self.session.post(
                f"{self.server_url}/process_text",
                params={"text": text},
                timeout=30
            )
            
            elapsed = time.time() - start_time
            response.raise_for_status()
            
            result = response.json()
            
            console.print(f"[green]✅ Processing complete ({elapsed:.2f}s)[/green]")
            return result
        
        except Exception as e:
            console.print(f"[red]❌ Error sending text: {e}[/red]")
            return None
    
    def play_response(self, text):
        """Play response text using system TTS."""
        try:
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()
            except:
                # Fallback: just print
                console.print(f"[yellow]⚠️  Could not play audio (install pyttsx3)[/yellow]")
        except Exception as e:
            console.print(f"[red]Error playing audio: {e}[/red]")
    
    def interactive_mode(self, use_audio=True):
        """Interactive conversation mode."""
        console.print("\n" + "="*70)
        console.print("🎤 Voice Agent Client - Interactive Mode")
        console.print("="*70)
        console.print()
        
        if use_audio:
            console.print("[yellow]Commands:[/yellow]")
            console.print("  ENTER         → Record voice (5s)")
            console.print("  'text hello'  → Send text")
            console.print("  'info'        → Show server info")
            console.print("  'quit'        → Exit")
        else:
            console.print("[yellow]Text mode - Type messages:[/yellow]")
            console.print("  'quit'        → Exit")
        
        console.print()
        
        while True:
            try:
                if use_audio:
                    user_input = input("\n> Press ENTER to record (or type command): ").strip().lower()
                else:
                    user_input = input("\n> Enter text: ").strip()
                
                if not user_input:
                    if use_audio:
                        # Record audio
                        audio = self.record_audio(DURATION)
                        if audio is not None:
                            result = self.send_audio(audio)
                            if result and result.get('success'):
                                console.print(f"\n[cyan]You:[/cyan] {result.get('transcribed')}")
                                console.print(f"[magenta]AI:[/magenta] {result.get('response')}")
                                
                                # Play response
                                self.play_response(result.get('response'))
                    continue
                
                if user_input == 'quit' or user_input == 'exit':
                    console.print("[yellow]👋 Goodbye![/yellow]")
                    break
                
                if user_input == 'info':
                    info = self.get_server_info()
                    if info:
                        console.print_json(data=info)
                    continue
                
                if user_input.startswith('text '):
                    text = user_input[5:].strip()
                else:
                    text = user_input
                
                # Send text
                result = self.send_text(text)
                if result and result.get('success'):
                    console.print(f"\n[cyan]You:[/cyan] {result.get('input')}")
                    console.print(f"[magenta]AI:[/magenta] {result.get('response')}")
                    
                    # Play response
                    self.play_response(result.get('response'))
            
            except KeyboardInterrupt:
                console.print("\n[yellow]👋 Interrupted[/yellow]")
                break
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")


def main():
    """Main entry point."""
    console.print("\n🚀 Voice Agent GPU Client Launcher\n")
    
    # Get server URL
    server_url = input("Enter GPU server URL [default: http://194.44.3.113:8000]: ").strip()
    if not server_url:
        server_url = DEFAULT_SERVER
    
    # Initialize client
    client = VoiceAgentClient(server_url=server_url)
    
    # Show server info
    console.print()
    info = client.get_server_info()
    if info:
        table = Table(title="Server Configuration")
        table.add_column("Component", style="cyan")
        table.add_column("Value", style="magenta")
        
        table.add_row("STT Model", info.get('models', {}).get('stt', 'N/A'))
        table.add_row("LLM Model", info.get('models', {}).get('slm', 'N/A'))
        
        gpu_info = info.get('gpu', {})
        if gpu_info.get('device') != 'CPU':
            table.add_row("GPU", gpu_info.get('device', 'N/A'))
            table.add_row("GPU Memory", f"{gpu_info.get('memory_total_gb', 0):.2f} GB")
        else:
            table.add_row("Processor", gpu_info.get('device'))
        
        console.print(table)
    
    console.print()
    
    # Choose mode
    console.print("[yellow]Select mode:[/yellow]")
    console.print("  1. Voice mode (use microphone)")
    console.print("  2. Text mode (type messages)")
    
    mode = input("\nChoice (1 or 2) [default 1]: ").strip() or "1"
    
    use_audio = mode == "1"
    
    # Run interactive mode
    client.interactive_mode(use_audio=use_audio)


if __name__ == "__main__":
    main()
