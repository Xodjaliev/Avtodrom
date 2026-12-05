"""
Rclone-based video downloader for stable Google Drive downloads.

This module replaces direct HTTP downloads with rclone, providing:
- Automatic resume on connection loss
- Built-in retries with exponential backoff
- Chunked downloads
- Rate limiting
- Support for all cloud providers

CRITICAL: rclone must be installed and configured.
"""
import asyncio
import subprocess
import os
import re
import logging
import shutil
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from utils.video_downloader import validate_video_file, extract_google_drive_id

logger = logging.getLogger(__name__)

# Rclone configuration
RCLONE_RETRIES = 10
RCLONE_LOW_LEVEL_RETRIES = 10
RCLONE_TIMEOUT = "300s"  # 5 minutes per operation
RCLONE_TRANSFERS = 1  # Single transfer at a time
RCLONE_CHECKERS = 1   # Single checker


def is_rclone_installed() -> bool:
    """Check if rclone is installed and accessible."""
    try:
        result = subprocess.run(
            ["rclone", "version"],
            capture_output=True,
            timeout=5
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def get_rclone_version() -> Optional[str]:
    """Get installed rclone version."""
    try:
        result = subprocess.run(
            ["rclone", "version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            # Parse version from first line
            lines = result.stdout.split('\n')
            if lines:
                match = re.search(r'v[\d.]+', lines[0])
                if match:
                    return match.group(0)
        return None
    except Exception:
        return None


def is_google_drive_configured() -> bool:
    """Check if Google Drive remote is configured in rclone."""
    try:
        result = subprocess.run(
            ["rclone", "listremotes"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            remotes = result.stdout.strip().split('\n')
            # Look for 'gdrive:' or similar
            return any('drive' in r.lower() for r in remotes if r.strip())
        return False
    except Exception:
        return False


def get_google_drive_remote() -> Optional[str]:
    """Get the name of configured Google Drive remote."""
    try:
        result = subprocess.run(
            ["rclone", "listremotes"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            remotes = result.stdout.strip().split('\n')
            for remote in remotes:
                if 'drive' in remote.lower() and remote.strip():
                    # Remove trailing colon
                    return remote.strip().rstrip(':')
        return None
    except Exception:
        return None


async def download_with_rclone(
    file_id: str,
    output_path: str,
    remote_name: str = None,
    progress_callback: Optional[callable] = None
) -> Dict[str, Any]:
    """
    Download file from Google Drive using rclone.
    
    This is the PRIMARY and ONLY method for downloading Google Drive files.
    HTTP downloads are NOT supported due to connection instability.
    
    Features:
    - Automatic resume on connection drops
    - Built-in retries with exponential backoff
    - Chunked downloads (64MB chunks)
    - Rate limiting
    - Atomic file operations (.part + os.replace)
    - Full video validation with ffprobe
    
    Args:
        file_id: Google Drive file ID
        output_path: Where to save the file (final name)
        remote_name: rclone remote name (auto-detected if None)
        progress_callback: Optional async callback(downloaded, total)
        
    Returns:
        Dict with:
        - success: bool
        - bytes_downloaded: int
        - error: Optional[str]
        - metadata: Optional[Dict] (if success)
    """
    output_path = Path(output_path)
    temp_path = Path(str(output_path) + ".part")
    # rclone writes the file under its ORIGINAL name. Give every download its
    # own empty staging folder: the old code downloaded straight into
    # VIDEOS_DIR and then took "the first file that is not .part" - i.e. any
    # other job's video - and moved it over this job's output.
    stage_dir = output_path.parent / f".rclone_{output_path.stem}_{uuid.uuid4().hex[:8]}"
    
    # Auto-detect remote if not provided
    if remote_name is None:
        remote_name = get_google_drive_remote()
        if not remote_name:
            return {
                'success': False,
                'bytes_downloaded': 0,
                'error': 'Google Drive remote not configured in rclone. Run: rclone config'
            }
    
    logger.info(f"Starting rclone download: {file_id}")
    logger.info(f"Remote: {remote_name}, Output: {temp_path.name}")
    
    # Build rclone command
    # Format: rclone copy gdrive:{file_id} /local/path --progress
    rclone_source = f"{remote_name}:{{{file_id}}}"
    
    cmd = [
        "rclone",
        "copy",
        rclone_source,
        str(stage_dir),
        "--drive-acknowledge-abuse",  # Download files marked as abuse
        # Stats go to stderr (drained below). The old --progress wrote to a
        # stdout pipe nobody read: after ~64 KB rclone blocked forever.
        "--stats", "2s",  # Update stats every 2 seconds
        "--stats-log-level", "NOTICE",
        "--stats-one-line",
        "--retries", str(RCLONE_RETRIES),
        "--low-level-retries", str(RCLONE_LOW_LEVEL_RETRIES),
        "--timeout", RCLONE_TIMEOUT,
        "--transfers", str(RCLONE_TRANSFERS),
        "--checkers", str(RCLONE_CHECKERS),
        "--no-traverse",  # Don't traverse entire directory tree
        "--drive-chunk-size", "64M",  # 64MB chunks
    ]
    
    logger.info(f"Executing: {' '.join(cmd)}")
    
    try:
        # Create a fresh, private staging directory
        stage_dir.mkdir(parents=True, exist_ok=True)
        
        # Run rclone as subprocess
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE
        )
        
        # Monitor progress
        downloaded = 0
        total = None
        stderr_tail = []
        
        async def monitor_progress():
            nonlocal downloaded, total
            
            async for line in process.stderr:
                line_str = line.decode('utf-8', errors='ignore')
                logger.debug(f"rclone: {line_str.strip()}")
                stderr_tail.append(line_str)
                del stderr_tail[:-80]  # keep the tail for error messages
                
                # Parse progress from rclone output
                # Format: "Transferred: 10.5 MiB / 100 MiB, 10%, 2 MiB/s, ETA 45s"
                if 'Transferred:' in line_str:
                    try:
                        # Extract transferred and total
                        match = re.search(r'Transferred:\s+([\d.]+\s+\w+)\s+/\s+([\d.]+\s+\w+)', line_str)
                        if match:
                            downloaded_str = match.group(1)
                            total_str = match.group(2)
                            
                            # Convert to bytes (rough estimate for callback)
                            downloaded = parse_size_string(downloaded_str)
                            total = parse_size_string(total_str)
                            
                            if progress_callback and total:
                                try:
                                    await progress_callback(downloaded, total)
                                except:
                                    pass
                    except Exception as e:
                        logger.debug(f"Failed to parse progress: {e}")
        
        # Start monitoring in background
        monitor_task = asyncio.create_task(monitor_progress())
        
        # Wait for rclone to complete
        returncode = await process.wait()
        
        # Wait for monitor to finish
        await monitor_task
        
        # Check exit code
        if returncode != 0:
            # stderr was consumed by monitor_progress; use its collected tail.
            stderr_str = "".join(stderr_tail)
            
            # Build detailed error message
            error_msg = f"rclone failed with exit code {returncode}"
            
            # Parse common rclone errors for better user feedback
            if 'not found' in stderr_str.lower():
                error_msg = "Файл не найден на Google Drive. Проверьте ссылку и права доступа."
            elif 'permission denied' in stderr_str.lower() or 'forbidden' in stderr_str.lower():
                error_msg = "Нет доступа к файлу. Убедитесь, что файл доступен по ссылке."
            elif 'quota' in stderr_str.lower():
                error_msg = "Превышена квота Google Drive. Попробуйте позже."
            elif 'too many requests' in stderr_str.lower():
                error_msg = "Слишком много запросов. Попробуйте через несколько минут."
            elif stderr_str:
                # Include first 500 chars of stderr for debugging
                error_msg += f": {stderr_str[:500]}"
            
            logger.error(f"rclone download failed: {error_msg}")
            logger.error(f"Full stderr: {stderr_str}")
            temp_path.unlink(missing_ok=True)
            
            return {
                'success': False,
                'bytes_downloaded': 0,
                'error': error_msg
            }
        
        # rclone downloads to temp directory with original filename
        # Find the downloaded file
        downloaded_files = [f for f in stage_dir.rglob("*") if f.is_file()]
        downloaded_file = None
        
        logger.info(f"Looking for downloaded file in {stage_dir}")
        logger.debug(f"Files found: {[f.name for f in downloaded_files]}")
        
        if len(downloaded_files) == 1:
            downloaded_file = downloaded_files[0]
            logger.info(f"Found downloaded file: {downloaded_file.name}")
        elif downloaded_files:
            return {
                'success': False,
                'bytes_downloaded': 0,
                'error': f'rclone скачал {len(downloaded_files)} файлов вместо одного — укажите ссылку на сам файл, а не на папку.'
            }
        
        if not downloaded_file or not downloaded_file.exists():
            logger.error(f"rclone completed but no file found in {temp_path.parent}")
            logger.error(f"Expected output: {output_path.name}")
            return {
                'success': False,
                'bytes_downloaded': 0,
                'error': 'rclone завершился, но файл не найден. Возможно, проблема с правами доступа.'
            }
        
        logger.info(f"rclone download completed: {downloaded_file.name}")
        
        # Get file size
        file_size = downloaded_file.stat().st_size
        logger.info(f"Download completed successfully: {file_size} bytes")
        
        # Verify minimum size
        MIN_VIDEO_SIZE = 5 * 1024 * 1024  # 5 MB
        if file_size < MIN_VIDEO_SIZE:
            logger.error(f"File too small: {file_size} bytes < {MIN_VIDEO_SIZE} bytes")
            downloaded_file.unlink(missing_ok=True)
            return {
                'success': False,
                'bytes_downloaded': file_size,
                'error': f'Файл слишком мал ({file_size} bytes). Возможно, это не видео.'
            }
        
        # Validate video file
        logger.info("Validating video file with ffprobe...")
        is_valid, error, metadata = await asyncio.get_running_loop().run_in_executor(
            None,
            validate_video_file,
            str(downloaded_file)
        )
        
        if not is_valid:
            downloaded_file.unlink(missing_ok=True)
            return {
                'success': False,
                'bytes_downloaded': file_size,
                'error': f"Video validation failed: {error}"
            }
        
        logger.info("Video validated successfully")
        
        # ATOMIC rename to final path
        logger.info(f"Performing atomic rename: {downloaded_file.name} -> {output_path.name}")
        
        try:
            os.replace(str(downloaded_file), str(output_path))
            logger.info(f"Download completed successfully: {output_path.name} ({file_size} bytes)")
        except OSError as e:
            downloaded_file.unlink(missing_ok=True)
            return {
                'success': False,
                'bytes_downloaded': file_size,
                'error': f"Failed to finalize download: {str(e)}"
            }
        
        return {
            'success': True,
            'bytes_downloaded': file_size,
            'error': None,
            'metadata': metadata
        }
        
    except asyncio.TimeoutError:
        temp_path.unlink(missing_ok=True)
        return {
            'success': False,
            'bytes_downloaded': 0,
            'error': "rclone timeout"
        }
    except Exception as e:
        temp_path.unlink(missing_ok=True)
        return {
            'success': False,
            'bytes_downloaded': 0,
            'error': f"rclone error: {str(e)}"
        }
    finally:
        # Whatever happened, never leave a staging folder (or a half-downloaded
        # multi-GB file in it) behind.
        shutil.rmtree(stage_dir, ignore_errors=True)


def parse_size_string(size_str: str) -> int:
    """
    Parse rclone size string to bytes.
    
    Examples: "10.5 MiB", "1.2 GiB", "500 KiB"
    """
    size_str = size_str.strip()
    
    # Extract number and unit
    match = re.match(r'([\d.]+)\s*(\w+)', size_str)
    if not match:
        return 0
    
    value = float(match.group(1))
    unit = match.group(2).upper()
    
    # Convert to bytes
    multipliers = {
        'B': 1,
        'K': 1024,
        'KB': 1024,
        'KIB': 1024,
        'M': 1024 ** 2,
        'MB': 1024 ** 2,
        'MIB': 1024 ** 2,
        'G': 1024 ** 3,
        'GB': 1024 ** 3,
        'GIB': 1024 ** 3,
        'T': 1024 ** 4,
        'TB': 1024 ** 4,
        'TIB': 1024 ** 4,
    }
    
    multiplier = multipliers.get(unit, 1)
    return int(value * multiplier)


async def check_rclone_health() -> Dict[str, Any]:
    """
    Check rclone installation and configuration health.
    
    Returns dict with:
    - installed: bool
    - version: Optional[str]
    - gdrive_configured: bool
    - remote_name: Optional[str]
    - status: str (ready/not_installed/not_configured)
    """
    installed = is_rclone_installed()
    
    if not installed:
        return {
            'installed': False,
            'version': None,
            'gdrive_configured': False,
            'remote_name': None,
            'status': 'not_installed'
        }
    
    version = get_rclone_version()
    gdrive_configured = is_google_drive_configured()
    remote_name = get_google_drive_remote() if gdrive_configured else None
    
    if not gdrive_configured:
        status = 'not_configured'
    else:
        status = 'ready'
    
    return {
        'installed': installed,
        'version': version,
        'gdrive_configured': gdrive_configured,
        'remote_name': remote_name,
        'status': status
    }
