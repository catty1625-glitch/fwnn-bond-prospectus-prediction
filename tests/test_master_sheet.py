"""
Tests for master sheet management.
"""

import pytest
import os
import tempfile
import shutil
from pathlib import Path
import pandas as pd

from src.data.master_sheet import MasterSheetManager


class TestMasterSheet:
    """Test master sheet manager."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.master_sheet_path = os.path.join(self.temp_dir, 'master_sheet.csv')
        self.prospectus_dir = os.path.join(self.temp_dir, 'prospectuses')
        Path(self.prospectus_dir).mkdir(parents=True, exist_ok=True)
        
        self.manager = MasterSheetManager(self.master_sheet_path, self.prospectus_dir)
    
    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_empty_prospectus_dir(self):
        """Test that empty prospectus directory raises error."""
        with pytest.raises(ValueError) as exc_info:
            self.manager.discover_pdfs()
        
        assert "No prospectuses found" in str(exc_info.value)
    
    def test_master_sheet_creation(self):
        """Test that master sheet is created with correct headers."""
        master_df = self.manager.load_master_sheet()
        
        expected_columns = [
            'filename', 'company_name', 'industry', 'file_path',
            'processed', 'date_processed', 'text_path', 'tables_path', 'notes'
        ]
        
        assert list(master_df.columns) == expected_columns
        assert len(master_df) == 0
    
    def test_add_new_files_empty(self):
        """Test adding files when directory is empty."""
        with pytest.raises(ValueError):
            self.manager.add_new_files()
    
    def test_mark_as_processed(self):
        """Test marking files as processed."""
        # Create a dummy entry
        df = pd.DataFrame([{
            'filename': 'test.pdf',
            'company_name': 'Test Corp',
            'industry': 'Finance',
            'file_path': '/path/to/test.pdf',
            'processed': False,
            'date_processed': None,
            'text_path': None,
            'tables_path': None,
            'notes': None
        }])
        df.to_csv(self.master_sheet_path, index=False)
        
        # Mark as processed
        self.manager.mark_as_processed(
            'test.pdf',
            text_path='/path/to/text.md',
            tables_path='/path/to/tables',
            notes='Test note'
        )
        
        # Verify
        master_df = self.manager.load_master_sheet()
        row = master_df[master_df['filename'] == 'test.pdf'].iloc[0]
        
        assert row['processed'] == True
        assert row['text_path'] == '/path/to/text.md'
        assert row['tables_path'] == '/path/to/tables'
        assert row['notes'] == 'Test note'
        assert pd.notna(row['date_processed'])

