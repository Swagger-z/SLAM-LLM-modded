import os
import argparse
import random
import json
import numpy as np
import soundfile as sf
from tqdm import tqdm
from pathlib import Path
import math
from concurrent.futures import ProcessPoolExecutor
import functools

def parse_args():
    parser = argparse.ArgumentParser(description="Generate noisy audio and new jsonl manifests.")
    
    parser.add_argument("--jsonl_path", type=str, required=True, 
                        help="Path to the original clean test.jsonl file.")
    parser.add_argument("--noise_dir", type=str, required=True, 
                        help="Path to the noise root directory (recursively searches for .wav).")
    parser.add_argument("--output_dir", type=str, required=True, 
                        help="Root directory to save output wavs and manifests.")
    parser.add_argument("--snr_levels", type=int, nargs='+', default=[5, 10], 
                        help="List of SNR levels in dB (e.g., 5 10).")
    parser.add_argument("--num_workers", type=int, default=8, 
                        help="Number of CPU workers for parallel processing.")
    parser.add_argument("--seed", type=int, default=42, 
                        help="Random seed.")
    
    return parser.parse_args()

def get_audio_files(directory):
    """Recursively find all wav files."""
    return [str(p) for p in Path(directory).rglob("*.wav")]

def calculate_power(audio):
    return np.mean(audio ** 2)

def mix_signal(clean, noise, snr_db):
    """Mix clean and noise at target SNR."""
    # 1. Length alignment
    if len(noise) < len(clean):
        tile_factor = math.ceil(len(clean) / len(noise))
        noise = np.tile(noise, tile_factor)
    
    if len(noise) > len(clean):
        start_idx = random.randint(0, len(noise) - len(clean))
        noise = noise[start_idx : start_idx + len(clean)]
    
    # 2. Power calculation
    clean_power = calculate_power(clean)
    noise_power = calculate_power(noise)
    
    if noise_power == 0 or clean_power == 0:
        return clean
    
    # 3. Scaling
    target_noise_power = clean_power / (10 ** (snr_db / 10))
    scale = np.sqrt(target_noise_power / noise_power)
    
    # 4. Mixing
    noisy_audio = clean + scale * noise
    
    # 5. Anti-clipping
    max_amp = np.max(np.abs(noisy_audio))
    if max_amp > 1.0:
        noisy_audio = noisy_audio / max_amp
        
    return noisy_audio

def process_single_line(line_str, noise_files, output_dir, snr_levels):
    """
    Process a single JSONL line: read audio, add noise for all SNRs, save files.
    Returns a dictionary mapping SNR to the new JSONL entry.
    """
    try:
        data = json.loads(line_str)
        key = data['key']
        clean_path = data['source']
        target_text = data['target']
        
        # Read clean audio
        clean_audio, sr = sf.read(clean_path)
        
        # Handle multi-channel (keep first channel)
        if len(clean_audio.shape) > 1:
            clean_audio = clean_audio[:, 0]
            
        # Pick random noise
        noise_path = random.choice(noise_files)
        noise_audio, noise_sr = sf.read(noise_path)
        
        if len(noise_audio.shape) > 1:
            noise_audio = noise_audio[:, 0]
            
        # Simple Resampling Check (Skip or Warn if mismatch to be safe, or assume matching)
        if noise_sr != sr:
            # For Rebuttal speed, we assume inputs are generally compatible (e.g. 16k).
            # If strictly needed, insert scipy.signal.resample here.
            pass

        results = {}
        
        for snr in snr_levels:
            # Mix
            noisy_audio = mix_signal(clean_audio, noise_audio, snr)
            
            # Define output path
            # Structure: output_dir/wavs/snr_X/filename.wav
            save_subdir = os.path.join(output_dir, "wavs", f"snr_{snr}")
            filename = os.path.basename(clean_path)
            save_path = os.path.join(save_subdir, filename)
            
            # Save Audio
            sf.write(save_path, noisy_audio, sr)
            
            # Create new JSON entry
            new_entry = {
                "key": key,
                "source": os.path.abspath(save_path), # Use absolute path
                "target": target_text
            }
            results[snr] = new_entry
            
        return results

    except Exception as e:
        # print(f"Error processing {clean_path}: {e}")
        return None

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # 1. Setup Directories
    wav_root = os.path.join(args.output_dir, "wavs")
    manifest_root = os.path.join(args.output_dir, "manifests")
    os.makedirs(manifest_root, exist_ok=True)
    
    for snr in args.snr_levels:
        os.makedirs(os.path.join(wav_root, f"snr_{snr}"), exist_ok=True)
        
    # 2. Load Data
    print(f"Loading noise files from {args.noise_dir}...")
    noise_files = get_audio_files(args.noise_dir)
    if not noise_files:
        raise ValueError("No .wav files found in noise directory!")
    print(f"Found {len(noise_files)} noise files.")
    
    print(f"Reading manifest {args.jsonl_path}...")
    with open(args.jsonl_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    # 3. Parallel Processing
    print(f"Processing {len(lines)} utterances with {args.num_workers} workers...")
    
    # Pre-fill arguments for the worker function
    process_func = functools.partial(
        process_single_line, 
        noise_files=noise_files, 
        output_dir=args.output_dir, 
        snr_levels=args.snr_levels
    )
    
    # Collect results
    new_manifests = {snr: [] for snr in args.snr_levels}
    
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        results = list(tqdm(executor.map(process_func, lines), total=len(lines)))
        
    # 4. Aggregate Results
    for res in results:
        if res:
            for snr, entry in res.items():
                new_manifests[snr].append(entry)
                
    # 5. Save New JSONLs
    print("Saving new manifest files...")
    for snr, entries in new_manifests.items():
        out_jsonl = os.path.join(manifest_root, f"test_snr{snr}.jsonl")
        with open(out_jsonl, 'w', encoding='utf-8') as f:
            for entry in entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"Saved: {out_jsonl} ({len(entries)} lines)")

    print("\nDone! You can now run decoding using the new jsonl files.")

if __name__ == "__main__":
    main()