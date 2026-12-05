"""
Unit tests for AvtoDrom Lap Counter.
"""
import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestLineCrossing:
    """Tests for line crossing detection."""
    
    def test_line_crossed_positive_direction(self):
        """Test line crossing in positive direction."""
        from lap_logic import line_crossed
        
        # Line from (0, 100) to (200, 100) - horizontal
        line = ((0, 100), (200, 100))
        
        # Crossing from above to below (negative to positive side)
        prev = (100, 80)  # Above line
        cur = (100, 120)  # Below line
        
        assert line_crossed(prev, cur, line, direction=1) == True
        
    def test_line_crossed_negative_direction(self):
        """Test line crossing in negative direction."""
        from lap_logic import line_crossed
        
        line = ((0, 100), (200, 100))
        
        # Crossing from below to above
        prev = (100, 120)  # Below line
        cur = (100, 80)   # Above line
        
        assert line_crossed(prev, cur, line, direction=-1) == True
        
    def test_line_not_crossed(self):
        """Test when line is not crossed."""
        from lap_logic import line_crossed
        
        line = ((0, 100), (200, 100))
        
        # Both points above line
        prev = (100, 80)
        cur = (100, 90)
        
        assert line_crossed(prev, cur, line, direction=1) == False
        
    def test_line_crossed_wrong_direction(self):
        """Test crossing in wrong direction returns False."""
        from lap_logic import line_crossed
        
        line = ((0, 100), (200, 100))
        
        # Crossing from above to below
        prev = (100, 80)
        cur = (100, 120)
        
        # But we're looking for opposite direction
        assert line_crossed(prev, cur, line, direction=-1) == False
        
    def test_line_crossed_prev_none(self):
        """Test with None previous centroid."""
        from lap_logic import line_crossed
        
        line = ((0, 100), (200, 100))
        cur = (100, 120)
        
        assert line_crossed(None, cur, line, direction=1) == False


class TestCentroid:
    """Tests for centroid calculation."""
    
    def test_centroid_calculation(self):
        """Test centroid is correctly calculated."""
        from lap_logic import centroid
        
        bbox = [100, 100, 200, 200]
        cx, cy = centroid(bbox)
        
        assert cx == 150
        assert cy == 150
        
    def test_centroid_non_square(self):
        """Test centroid for non-square bbox."""
        from lap_logic import centroid
        
        bbox = [0, 0, 100, 50]
        cx, cy = centroid(bbox)
        
        assert cx == 50
        assert cy == 25


class TestTimestamp:
    """Tests for timestamp calculation."""
    
    def test_timestamp_from_frame(self):
        """Test timestamp calculation from frame index."""
        from utils.ffmpeg_utils import timestamp_from_frame
        
        # At 5 fps, frame 300 = 60 seconds = 01:00
        seconds, mmss = timestamp_from_frame(300, fps=5)
        
        assert seconds == 60.0
        assert mmss == "01:00"
        
    def test_timestamp_complex(self):
        """Test more complex timestamp."""
        from utils.ffmpeg_utils import timestamp_from_frame
        
        # At 5 fps, frame 825 = 165 seconds = 02:45
        seconds, mmss = timestamp_from_frame(825, fps=5)
        
        assert seconds == 165.0
        assert mmss == "02:45"
        
    def test_timestamp_zero(self):
        """Test timestamp at frame 0."""
        from utils.ffmpeg_utils import timestamp_from_frame
        
        seconds, mmss = timestamp_from_frame(0, fps=5)
        
        assert seconds == 0.0
        assert mmss == "00:00"


@pytest.mark.slow
class TestOverlayText:
    """Tests for text overlay on images."""
    
    def test_overlay_text_creates_image(self):
        """Test that overlay_text returns valid image."""
        from processor import overlay_text
        
        # Create test image
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (128, 128, 128)  # Gray
        
        result = overlay_text(img, "01:30", "AB123CD")
        
        assert result is not None
        assert result.shape[0] >= 480
        assert result.shape[1] >= 640
        
    def test_overlay_text_unknown_plate(self):
        """Test overlay with UNKNOWN plate."""
        from processor import overlay_text
        
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        
        result = overlay_text(img, "02:45", "UNKNOWN")
        
        assert result is not None


@pytest.mark.slow
class TestEvidenceImage:
    """Tests for evidence image creation."""
    
    def test_create_evidence_image(self):
        """Test evidence image creation with overlay."""
        from processor import create_evidence_image
        
        # Create test frame
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:] = (100, 150, 200)
        
        # Draw a "car" rectangle
        cv2.rectangle(frame, (500, 400), (700, 550), (0, 0, 255), -1)
        
        bbox = [500, 400, 700, 550]
        
        result = create_evidence_image(
            frame=frame,
            bbox=bbox,
            time_str="01:30",
            plate_str="TEST123"
        )
        
        assert result is not None
        # Minimum width should be 640
        assert result.shape[1] >= 640


class TestIoU:
    """Tests for IoU calculation."""
    
    def test_iou_identical(self):
        """Test IoU of identical boxes."""
        from lap_logic import iou
        
        box1 = [100, 100, 200, 200]
        box2 = [100, 100, 200, 200]
        
        assert iou(box1, box2) == 1.0
        
    def test_iou_no_overlap(self):
        """Test IoU of non-overlapping boxes."""
        from lap_logic import iou
        
        box1 = [0, 0, 100, 100]
        box2 = [200, 200, 300, 300]
        
        assert iou(box1, box2) == 0.0
        
    def test_iou_partial_overlap(self):
        """Test IoU of partially overlapping boxes."""
        from lap_logic import iou
        
        box1 = [0, 0, 100, 100]
        box2 = [50, 50, 150, 150]
        
        result = iou(box1, box2)
        
        # Overlap: 50x50 = 2500
        # Union: 10000 + 10000 - 2500 = 17500
        # IoU: 2500 / 17500 ≈ 0.143
        assert 0.1 < result < 0.2


# Integration test (requires model and proper setup)
@pytest.mark.slow
class TestIntegration:
    """Integration tests (may require additional setup)."""
    
    @pytest.mark.skipif(
        not Path("test_video.mp4").exists(),
        reason="Test video not found"
    )
    def test_process_video(self):
        """Test full video processing pipeline."""
        from processor import process_video
        from db import ensure_tables
        
        ensure_tables()
        
        result = process_video(
            video_path="test_video.mp4",
            job_id="test_integration",
            notify_callback=None
        )
        
        assert result['status'] == 'completed'
        assert 'total_tracks' in result
        assert 'total_laps' in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
