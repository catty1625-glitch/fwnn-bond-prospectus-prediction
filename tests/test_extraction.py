"""
Tests for PDF extraction.
"""

import pytest
import os
import tempfile
import shutil
from pathlib import Path

from src.data.pdf_extractor import PDFExtractor


class TestPDFExtractor:
    """Test PDF extractor."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.text_dir = os.path.join(self.temp_dir, 'text')
        self.tables_dir = os.path.join(self.temp_dir, 'tables')
        
        self.extractor = PDFExtractor(self.text_dir, self.tables_dir)
    
    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_directory_creation(self):
        """Test that output directories are created."""
        assert os.path.exists(self.text_dir)
        assert os.path.exists(self.tables_dir)
    
    def test_extract_nonexistent_pdf(self):
        """Test extraction from non-existent PDF."""
        pdf_path = Path(self.temp_dir) / "nonexistent.pdf"
        
        # Should handle gracefully
        text_path = self.extractor.extract_text(pdf_path, "test")
        assert os.path.exists(text_path)  # Error file is created

