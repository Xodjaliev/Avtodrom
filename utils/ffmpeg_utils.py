"""FFmpeg utilities for video processing."""
import ffmpeg
from typing import Tuple


def get_video_metadata(video_path: str) -> dict:
    """
    Get video metadata using ffprobe.
    
    Returns:
        dict with keys: fps, duration, width, height, rotation
    """
    try:
        probe = ffmpeg.probe(video_path)
        video_stream = next(
            (stream for stream in probe['streams'] if stream['codec_type'] == 'video'),
            None
        )
        if not video_stream:
            raise ValueError("No video stream found")
        
        # Extract FPS
        fps_str = video_stream.get('r_frame_rate', '25/1')
        if '/' in fps_str:
            num, den = map(int, fps_str.split('/'))
            fps = num / den if den != 0 else 25.0
        else:
            fps = float(fps_str)
        
        # Extract duration
        duration = float(video_stream.get('duration', 0))
        if duration == 0:
            duration = float(probe.get('format', {}).get('duration', 0))
        
        # Extract dimensions
        width = int(video_stream.get('width', 1920))
        height = int(video_stream.get('height', 1080))
        
        # Extract rotation from side_data or tags
        rotation = 0
        if 'side_data_list' in video_stream:
            for side_data in video_stream['side_data_list']:
                if 'rotation' in side_data:
                    rotation = int(side_data['rotation'])
        if rotation == 0 and 'tags' in video_stream:
            rotation = int(video_stream['tags'].get('rotate', 0))
        
        return {
            'fps': fps,
            'duration': duration,
            'width': width,
            'height': height,
            'rotation': rotation
        }
    except Exception as e:
        # Fallback defaults
        return {
            'fps': 25.0,
            'duration': 0,
            'width': 1920,
            'height': 1080,
            'rotation': 0
        }


def timestamp_from_frame(frame_idx: int, fps: float) -> Tuple[float, str]:
    """
    Calculate timestamp from frame index.
    
    Args:
        frame_idx: 0-based frame index
        fps: Video FPS
        
    Returns:
        Tuple of (seconds, "mm:ss" string)
    """
    seconds = frame_idx / fps if fps > 0 else 0
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return seconds, f"{minutes:02d}:{secs:02d}"
