"""Safe video downloader with validation and atomic operations.

Features:
- Google Drive direct link extraction
- Content-Type validation
- Video file validation via ffprobe
- Streaming download (memory efficient)
- Progress tracking
- Atomic file operations (.part + os.replace)
- Race condition prevention
"""
import re
import asyncio
import subprocess
import json
import os
from pathlib import Path
from typing import Optional, Callable, Dict, Any, Tuple
from urllib.parse import urlparse, parse_qs, unquote
import aiohttp
import logging

logger = logging.getLogger(__name__)

# Supported video MIME types
VIDEO_MIME_TYPES = {
    'video/mp4',
    'video/quicktime',
    'video/x-msvideo',
    'video/x-matroska',
    'video/webm',
    'video/x-flv',
    'video/x-ms-wmv',
    'application/octet-stream'  # Sometimes used for video
}

# Minimum valid video size (5 MB) - prevents HTML pages
MIN_VIDEO_SIZE = 5 * 1024 * 1024

# Download chunk size
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB


def extract_google_drive_id(url: str) -> Optional[str]:
    """
    Extract file ID from Google Drive URL.
    
    Supports formats:
    - https://drive.google.com/file/d/FILE_ID/view
    - https://drive.google.com/open?id=FILE_ID
    - https://drive.google.com/uc?id=FILE_ID
    
    Args:
        url: Google Drive URL
        
    Returns:
        File ID or None
    """
    # Pattern 1: /file/d/FILE_ID/
    match = re.search(r'/file/d/([a-zA-Z0-9_-]+)', url)
    if match:
        return match.group(1)
    
    # Pattern 2: ?id=FILE_ID or &id=FILE_ID
    match = re.search(r'[?&]id=([a-zA-Z0-9_-]+)', url)
    if match:
        return match.group(1)
    
    return None


def convert_to_direct_link(url: str) -> str:
    """
    Convert file hosting URL to direct download link.
    
    IMPORTANT: Google Drive URLs are NOT supported here.
    Use rclone for Google Drive downloads instead.
    
    Args:
        url: Original URL
        
    Returns:
        Direct download URL
        
    Raises:
        ValueError: If Google Drive URL is detected
    """
    # Google Drive - NOT SUPPORTED, use rclone instead
    file_id = extract_google_drive_id(url)
    if file_id:
        logger.error(f"Google Drive URL detected but not supported in HTTP downloader")
        raise ValueError(
            "Google Drive downloads via HTTP are not supported. "
            "Use rclone downloader for stable Google Drive downloads."
        )
    
    # Dropbox: add ?dl=1
    if 'dropbox.com' in url:
        logger.info("Detected Dropbox URL")
        if 'dl=' in url:
            url = re.sub(r'dl=\d', 'dl=1', url)
        else:
            url += '&dl=1' if '?' in url else '?dl=1'
        return url
    
    # Yandex Disk: no conversion needed usually
    if 'disk.yandex' in url:
        logger.info("Detected Yandex Disk URL")
    
    return url


async def handle_google_drive_confirm(
    session: aiohttp.ClientSession,
    url: str
) -> Tuple[str, Optional[aiohttp.ClientResponse]]:
    """
    DEPRECATED: This function is no longer used.
    
    Google Drive downloads should use rclone instead of HTTP.
    This function is kept for backwards compatibility only.
    
    Args:
        session: aiohttp session
        url: Google Drive download URL
        
    Returns:
        Tuple of (final_url, response or None)
    """
    logger.warning("handle_google_drive_confirm is deprecated. Use rclone for Google Drive.")
    raise ValueError(
        "Google Drive HTTP downloads are deprecated. "
        "Use rclone downloader for stable downloads."
    )


async def validate_content_type(
    response: aiohttp.ClientResponse,
    url: str
) -> Tuple[bool, Optional[str]]:
    """
    Validate response Content-Type.
    
    Args:
        response: HTTP response
        url: Original URL (for logging)
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    content_type = response.headers.get('Content-Type', '').lower()
    
    # Check for HTML (redirect, error page)
    if 'text/html' in content_type:
        return False, "URL returned HTML page instead of video file. Check if link is direct download."
    
    # Check for valid video MIME type
    is_video = any(mime in content_type for mime in VIDEO_MIME_TYPES)
    
    if not is_video and content_type:
        # Sometimes servers don't set proper Content-Type
        # We'll allow it but log a warning
        logger.warning(f"Unexpected Content-Type: {content_type}")
    
    return True, None


def validate_video_file(file_path: str) -> Tuple[bool, Optional[str], Optional[Dict]]:
    """
    Validate video file using ffprobe.

    A plain (blocking) function on purpose: callers run it in a thread via
    run_in_executor. It used to be `async def`, so the executor returned an
    un-awaited coroutine and EVERY URL / Google Drive download failed at the
    very end with "cannot unpack non-iterable coroutine object".

    Args:
        file_path: Path to video file
        
    Returns:
        Tuple of (is_valid, error_message, metadata)
    """
    try:
        # Run ffprobe
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-show_format',
            '-show_streams',
            '-print_format', 'json',
            file_path
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode != 0:
            error = result.stderr.strip() if result.stderr else "Unknown ffprobe error"
            
            # Check for common errors
            if 'moov atom not found' in error.lower():
                return False, "Invalid MP4: missing moov atom (file may be corrupted or incomplete)", None
            elif 'invalid data found' in error.lower():
                return False, "Invalid video file: corrupted or unsupported format", None
            else:
                return False, f"Video validation failed: {error}", None
        
        # Parse ffprobe output
        try:
            metadata = json.loads(result.stdout)
        except json.JSONDecodeError:
            return False, "Failed to parse video metadata", None
        
        # Check if file has video streams
        streams = metadata.get('streams', [])
        has_video = any(s.get('codec_type') == 'video' for s in streams)
        
        if not has_video:
            return False, "File has no video streams", None
        
        # Get basic info
        format_info = metadata.get('format', {})
        duration = float(format_info.get('duration', 0))
        size = int(format_info.get('size', 0))
        
        # Validate duration
        if duration < 1:
            return False, "Video is too short (< 1 second)", None
        
        # Validate size
        if size < MIN_VIDEO_SIZE:
            return False, f"File too small ({size} bytes), may not be a valid video", None
        
        logger.info(
            f"Video validated: duration={duration:.1f}s, "
            f"size={size} bytes, streams={len(streams)}"
        )
        
        return True, None, metadata
    
    except subprocess.TimeoutExpired:
        return False, "Video validation timeout", None
    except FileNotFoundError:
        return False, "ffprobe not found. Please install ffmpeg.", None
    except Exception as e:
        return False, f"Validation error: {str(e)}", None


async def download_video(
    url: str,
    output_path: str,
    max_bytes: Optional[int] = None,
    progress_callback: Optional[Callable] = None
) -> Dict[str, Any]:
    """
    Download video from URL with full validation and atomic write.
    
    CRITICAL: Uses atomic file operations to prevent race conditions:
    1. Downloads to temporary .part file
    2. Validates downloaded file
    3. Performs fsync() to ensure disk write
    4. Atomically renames via os.replace() to final name
    
    This function:
    1. Converts to direct link (Google Drive, Dropbox)
    2. Handles Google Drive confirmation
    3. Validates Content-Type
    4. Streams download to .part file
    5. Validates video with ffprobe
    6. Atomic rename to final path
    
    Args:
        url: Video URL
        output_path: Where to save video (final name)
        max_bytes: Optional size limit
        progress_callback: Optional callback(downloaded, total)
        
    Returns:
        Dict with keys:
        - success: bool
        - bytes_downloaded: int
        - error: Optional[str]
        - metadata: Optional[Dict] (if success)
    """
    downloaded = 0
    output_path = Path(output_path)
    temp_path = Path(str(output_path) + ".part")  # Temporary download file
    
    try:
        # Step 1: Convert to direct link
        direct_url = convert_to_direct_link(url)
        logger.info(f"Download started: {direct_url[:100]}...")
        logger.info(f"Downloading to temporary file: {temp_path.name}")
        
        # Step 2: Download with validation
        timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_read=120)
        
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Direct HTTP download (Google Drive URLs should have been rejected earlier)
            final_url = direct_url
            response = await session.get(final_url, allow_redirects=True)
            response = await response.__aenter__()
            
            try:
                # Check status
                if response.status != 200:
                    return {
                        'success': False,
                        'bytes_downloaded': 0,
                        'error': f"HTTP {response.status}: {response.reason}"
                    }
                
                # Step 3: Validate Content-Type
                is_valid, error = await validate_content_type(response, url)
                if not is_valid:
                    return {
                        'success': False,
                        'bytes_downloaded': 0,
                        'error': error
                    }
                
                # Check size
                content_length = response.headers.get('Content-Length')
                total_size = int(content_length) if content_length else None
                
                if total_size:
                    if total_size < MIN_VIDEO_SIZE:
                        return {
                            'success': False,
                            'bytes_downloaded': 0,
                            'error': f"File too small ({total_size} bytes), probably not a video"
                        }
                    
                    if max_bytes and total_size > max_bytes:
                        return {
                            'success': False,
                            'bytes_downloaded': 0,
                            'error': f"File too large: {total_size} bytes (limit: {max_bytes})"
                        }
                
                # Step 4: Stream download to temporary .part file
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(temp_path, 'wb') as f:
                    async for chunk in response.content.iter_chunked(CHUNK_SIZE):
                        if not chunk:
                            break
                        
                        f.write(chunk)
                        downloaded += len(chunk)
                        
                        # Check size limit
                        if max_bytes and downloaded > max_bytes:
                            temp_path.unlink(missing_ok=True)
                            return {
                                'success': False,
                                'bytes_downloaded': downloaded,
                                'error': f"Download exceeded limit: {downloaded} > {max_bytes}"
                            }
                        
                        # Progress callback
                        if progress_callback:
                            try:
                                await progress_callback(downloaded, total_size)
                            except:
                                pass
                    
                    # CRITICAL: Ensure all data is written to disk
                    f.flush()
                    os.fsync(f.fileno())
                
                logger.info(f"Download finished: {downloaded} bytes written to temp file")
                
                # Check minimum size after download
                if downloaded < MIN_VIDEO_SIZE:
                    temp_path.unlink(missing_ok=True)
                    return {
                        'success': False,
                        'bytes_downloaded': downloaded,
                        'error': f"Downloaded file too small ({downloaded} bytes), probably not a video"
                    }
                
                # Step 5: Validate video file (from temp .part file)
                logger.info(f"Validating video file ({downloaded} bytes)...")
                is_valid, error, metadata = await asyncio.get_running_loop().run_in_executor(
                    None,
                    validate_video_file,
                    str(temp_path)
                )
                
                if not is_valid:
                    temp_path.unlink(missing_ok=True)
                    return {
                        'success': False,
                        'bytes_downloaded': downloaded,
                        'error': f"Video validation failed: {error}"
                    }
                
                logger.info("Video validated successfully")
                
                # Step 6: ATOMIC rename from .part to final name
                # This is the critical moment - file becomes visible atomically
                logger.info(f"Performing atomic rename: {temp_path.name} -> {output_path.name}")
                
                try:
                    # os.replace() is atomic on all platforms
                    os.replace(str(temp_path), str(output_path))
                    logger.info(f"Download completed successfully: {output_path.name} ({downloaded} bytes)")
                except OSError as e:
                    # If rename fails, clean up temp file
                    temp_path.unlink(missing_ok=True)
                    return {
                        'success': False,
                        'bytes_downloaded': downloaded,
                        'error': f"Failed to finalize download: {str(e)}"
                    }
                
                return {
                    'success': True,
                    'bytes_downloaded': downloaded,
                    'error': None,
                    'metadata': metadata
                }
            
            finally:
                await response.__aexit__(None, None, None)
    
    except aiohttp.ClientError as e:
        temp_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)  # Clean up both just in case
        return {
            'success': False,
            'bytes_downloaded': downloaded,
            'error': f"Network error: {str(e)}"
        }
    except asyncio.TimeoutError:
        temp_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        return {
            'success': False,
            'bytes_downloaded': downloaded,
            'error': "Download timeout"
        }
    except Exception as e:
        temp_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        return {
            'success': False,
            'bytes_downloaded': downloaded,
            'error': f"Download error: {str(e)}"
        }


def validate_video_file_sync(file_path: str) -> Tuple[bool, Optional[str], Optional[Dict]]:
    """
    Synchronous wrapper for validate_video_file.
    
    Use this when you need to validate a file that's already downloaded.
    """
    return validate_video_file(file_path)
