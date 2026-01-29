import numpy as np
import pyaudio
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import threading
import os
import sys
from pydub import AudioSegment

# --- CONFIGURATION ---
CHUNK = 512            # Large chunk for good bass resolution
FILENAME = 'song.mp3'   # Your file

# --- SHARED VARIABLES ---
global_fft_data = np.zeros(CHUNK // 2)
global_bar_data = np.zeros(9) # Adjusted to 9 to match your custom_bands length
stream_running = True

def fft(x):
    """
    A recursive implementation of the 1D Cooley-Tukey FFT.
    Input: x (list or numpy array of complex or real numbers)
    Output: list of complex numbers representing the frequency spectrum
    """
    N = len(x)
    
    # Base case: If the array is length 1, the FFT is just the number itself
    if N <= 1:
        return x
    
    # Split into even and odd indices
    even = fft(x[0::2])
    odd =  fft(x[1::2])
    
    # Combine (The "Butterfly" Operation)
    T = [np.exp(-2j * np.pi * k / N) * odd[k] for k in range(N // 2)]
    
    # Create the result array (Top half + Bottom half)
    return [even[k] + T[k] for k in range(N // 2)] + \
           [even[k] - T[k] for k in range(N // 2)]
# --- CUSTOM BANDS ---
custom_bands = [
    (20, 60, "Sub"), (60, 250, "Bass"), (250, 500, "LowMid"),
    (500, 1500, "Mid"), (1500, 3000, "UpMid"), (3000, 5000, "Pres"),
    (5000, 10000, "High"), (10000, 15000, "15k"), (15000, 20000, "20k")
]

# --- 1. SETUP AUDIO ---
print("Loading MP3...")
if getattr(sys, 'frozen', False):
    script_dir = os.path.dirname(sys.executable)
else:
    script_dir = os.path.dirname(os.path.abspath(__file__))
music_path = os.path.join(script_dir, FILENAME)

try:
    audio = AudioSegment.from_file(music_path)
except Exception as e:
    print(f"Error: {e}")
    sys.exit()

CHANNELS = audio.channels
RATE = audio.frame_rate

def get_index(hz): return int(hz * CHUNK / RATE)

# --- 2. THE AUDIO THREAD ---
def audio_thread_function():
    global global_fft_data, global_bar_data, stream_running
    
    p = pyaudio.PyAudio()
    stream = p.open(format=p.get_format_from_width(audio.sample_width),
                    channels=CHANNELS, rate=RATE, output=True)
    
    raw_data = audio.raw_data
    total_len = len(raw_data)
    current_pos = 0
    
    print("Audio Thread Started.")
    
    while current_pos < total_len and stream_running:
        byte_chunk = raw_data[current_pos : current_pos + (CHUNK * audio.sample_width * CHANNELS)]
        current_pos += len(byte_chunk)
        stream.write(byte_chunk)
        
        data_int = np.frombuffer(byte_chunk, dtype=np.int16)
        if CHANNELS == 2: data_int = data_int[::2]
        if len(data_int) < CHUNK: break

        data_np = fft(data_int)
        magnitude = np.abs(data_np[:CHUNK // 2])
        
        # 1. Update Line Data
        global_fft_data = 20 * np.log10(magnitude + 1e-10) - 20
        
        # 2. Update Bar Data
        temp_bars = []
        for (start, end, label) in custom_bands:
            idx_start, idx_end = get_index(start), get_index(end)
            if idx_end <= idx_start: idx_end = idx_start + 1
            
            # Average the magnitude
            avg = np.mean(magnitude[idx_start:idx_end])
            
            # Calculate dB
            db_val = 20 * np.log10(avg + 1e-10)
            
            # --- THE FIX: CLEAN UP NOISE ---
            # If the value is negative (silence), Force it to 0
            if db_val < 0:
                db_val = 0
                
            temp_bars.append(db_val)
            
        global_bar_data = np.array(temp_bars)
        
    stream.stop_stream()
    stream.close()
    p.terminate()
    stream_running = False
    print("Audio Finished.")

t = threading.Thread(target=audio_thread_function, daemon=True)
t.start()

# --- 4. SETUP THE GUI ---
print("Starting GUI...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
plt.subplots_adjust(hspace=0.4)

# Top Plot
x = np.linspace(0, RATE / 2, CHUNK // 2)
line, = ax1.plot(x, np.zeros(CHUNK // 2), color='blue')
ax1.set_ylim(0, 120)
ax1.set_xlim(20, 20000) # Extended to 20k to match your bands
ax1.set_title("Real-Time Spectrum")
ax1.grid(True)
ax1.set_ylabel("dB") # Added label here too

# Bottom Plot (Bar Chart)
num_bars = len(custom_bands)
# Setup x-axis
bars = ax2.bar(range(num_bars), np.zeros(num_bars), color='orange')
ax2.set_xticks(range(num_bars))
ax2.set_xticklabels([b[2] for b in custom_bands])

# Setup y-axis
ax2.set_ylim(0, 150)
ax2.set_ylabel("dB") # <--- ADDED LABEL HERE

def update_graph(frame):
    line.set_ydata(global_fft_data)
    for bar, h in zip(bars, global_bar_data):
        bar.set_height(h)
    return line, *bars

ani = animation.FuncAnimation(fig, update_graph, interval=30, blit=False, cache_frame_data=False)
plt.show()
stream_running = False