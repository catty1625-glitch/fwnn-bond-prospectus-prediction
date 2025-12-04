"""
Master sheet management for tracking prospectus processing status.
"""

import os
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class MasterSheetManager:
    """Manages the master sheet CSV that tracks prospectus processing."""
    
    def __init__(self, master_sheet_path: str, prospectus_dir: str):
        """
        Initialize master sheet manager.
        
        Args:
            master_sheet_path: Path to master_sheet.csv
            prospectus_dir: Directory containing prospectus PDFs
        """
        self.master_sheet_path = master_sheet_path
        self.prospectus_dir = Path(prospectus_dir)
        
        # Ensure master sheet exists
        self._ensure_master_sheet_exists()
    
    def _ensure_master_sheet_exists(self):
        """Create master sheet with headers if it doesn't exist."""
        if not os.path.exists(self.master_sheet_path):
            df = pd.DataFrame(columns=[
                'filename', 'company_name', 'industry', 'file_path',
                'processed', 'date_processed', 'text_path', 'tables_path', 'notes'
            ])
            df.to_csv(self.master_sheet_path, index=False)
            logger.info(f"Created master sheet at {self.master_sheet_path}")
    
    def discover_pdfs(self) -> List[Path]:
        """
        Discover all PDF files in prospectus directory.
        
        Returns:
            List of PDF file paths
            
        Raises:
            ValueError: If no PDFs found
        """
        if not self.prospectus_dir.exists():
            self.prospectus_dir.mkdir(parents=True, exist_ok=True)
            logger.warning(f"Created prospectus directory: {self.prospectus_dir}")
        
        pdf_files = list(self.prospectus_dir.glob("*.pdf"))
        
        if len(pdf_files) == 0:
            raise ValueError(
                "No prospectuses found in ./data/prospectuses/ — "
                "please add real prospectus PDFs and re-run."
            )
        
        logger.info(f"Discovered {len(pdf_files)} PDF files")
        return pdf_files
    
    def load_master_sheet(self) -> pd.DataFrame:
        """Load master sheet as DataFrame."""
        if not os.path.exists(self.master_sheet_path):
            return pd.DataFrame(columns=[
                'filename', 'company_name', 'industry', 'file_path',
                'processed', 'date_processed', 'text_path', 'tables_path', 'notes'
            ])
        return pd.read_csv(self.master_sheet_path)
    
    def save_master_sheet(self, df: pd.DataFrame):
        """Save master sheet DataFrame to CSV."""
        df.to_csv(self.master_sheet_path, index=False)
        logger.debug(f"Saved master sheet with {len(df)} rows")
    
    def get_unprocessed_files(self) -> List[Dict]:
        """
        Get list of PDF files not yet processed.
        
        Returns:
            List of dictionaries with file information
        """
        try:
            pdf_files = self.discover_pdfs()
        except ValueError as e:
            logger.error(str(e))
            return []
        
        master_df = self.load_master_sheet()
        processed_filenames = set(master_df['filename'].values) if len(master_df) > 0 else set()
        
        unprocessed = []
        for pdf_path in pdf_files:
            filename = pdf_path.name
            if filename not in processed_filenames:
                unprocessed.append({
                    'filename': filename,
                    'file_path': str(pdf_path),
                    'company_name': 'UNKNOWN',
                    'industry': 'UNKNOWN'
                })
        
        return unprocessed
    
    def extract_metadata_from_pdf(self, pdf_path: Path) -> Dict[str, str]:
        """
        Extract company name and industry from PDF (first page).
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary with company_name and industry
        """
        try:
            import pdfplumber
            
            with pdfplumber.open(pdf_path) as pdf:
                if len(pdf.pages) == 0:
                    return {'company_name': 'UNKNOWN', 'industry': 'UNKNOWN'}
                
                # Extract text from first page
                first_page = pdf.pages[0]
                text = first_page.extract_text() or ""
                
                # Try to extract company name (look for common patterns)
                company_name = 'UNKNOWN'
                industry = 'UNKNOWN'
                
                # Simple heuristics (can be improved)
                lines = text.split('\n')[:20]  # First 20 lines
                for line in lines:
                    line_upper = line.upper().strip()
                    # Look for company indicators
                    if any(keyword in line_upper for keyword in ['INC.', 'CORP.', 'LTD.', 'LLC', 'COMPANY']):
                        # Extract potential company name
                        words = line.split()
                        if len(words) > 0:
                            company_name = ' '.join(words[:3])  # First 3 words
                            break
                    
                    # Look for industry keywords
                    if any(keyword in line_upper for keyword in ['FINANCIAL', 'BANK', 'BOND', 'SECURITIES']):
                        industry = 'Financial Services'
                
                # If still unknown, try filename
                if company_name == 'UNKNOWN':
                    # Remove .pdf extension and use as fallback
                    company_name = pdf_path.stem.replace('_', ' ').title()
                
                return {
                    'company_name': company_name,
                    'industry': industry
                }
                
        except Exception as e:
            logger.warning(f"Error extracting metadata from {pdf_path}: {e}")
            return {
                'company_name': pdf_path.stem.replace('_', ' ').title(),
                'industry': 'UNKNOWN'
            }
    
    def add_new_files(self) -> int:
        """
        Discover new PDFs and add them to master sheet with processed=False.
        
        Returns:
            Number of new files added
        """
        unprocessed = self.get_unprocessed_files()
        
        if len(unprocessed) == 0:
            logger.info("No new files to add to master sheet")
            return 0
        
        master_df = self.load_master_sheet()
        
        new_rows = []
        for file_info in unprocessed:
            # Extract metadata from PDF
            pdf_path = Path(file_info['file_path'])
            metadata = self.extract_metadata_from_pdf(pdf_path)
            
            new_row = {
                'filename': file_info['filename'],
                'company_name': metadata['company_name'],
                'industry': metadata['industry'],
                'file_path': file_info['file_path'],
                'processed': False,
                'date_processed': None,
                'text_path': None,
                'tables_path': None,
                'notes': None
            }
            new_rows.append(new_row)
        
        # Append new rows
        new_df = pd.DataFrame(new_rows)
        master_df = pd.concat([master_df, new_df], ignore_index=True)
        self.save_master_sheet(master_df)
        
        logger.info(f"Added {len(new_rows)} new files to master sheet")
        return len(new_rows)
    
    def mark_as_processed(self, filename: str, text_path: str, tables_path: str, notes: Optional[str] = None):
        """
        Mark a file as processed in the master sheet.
        
        Args:
            filename: Name of the PDF file
            text_path: Path to extracted text file
            tables_path: Path to extracted tables directory/file
            notes: Optional notes about processing
        """
        master_df = self.load_master_sheet()
        
        if len(master_df) == 0:
            logger.warning("Master sheet is empty, cannot mark file as processed")
            return
        
        mask = master_df['filename'] == filename
        if not mask.any():
            logger.warning(f"File {filename} not found in master sheet")
            return
        
        master_df.loc[mask, 'processed'] = True
        master_df.loc[mask, 'date_processed'] = datetime.now().isoformat()
        master_df.loc[mask, 'text_path'] = text_path
        master_df.loc[mask, 'tables_path'] = tables_path
        if notes:
            master_df.loc[mask, 'notes'] = notes
        
        self.save_master_sheet(master_df)
        logger.info(f"Marked {filename} as processed")
    
    def remove_missing_files(self) -> int:
        """
        Remove entries from master sheet for PDF files that no longer exist.
        
        Returns:
            Number of entries removed
        """
        master_df = self.load_master_sheet()
        
        if len(master_df) == 0:
            return 0
        
        # Get list of existing PDF files
        existing_pdfs = set()
        if self.prospectus_dir.exists():
            existing_pdfs = {f.name for f in self.prospectus_dir.glob("*.pdf")}
        
        # Find entries where the file doesn't exist
        removed_files = []
        rows_to_keep = []
        
        for idx, row in master_df.iterrows():
            filename = row['filename']
            file_path = Path(row.get('file_path', ''))
            
            # Check if file exists (either by filename in directory or by file_path)
            file_exists = False
            if filename in existing_pdfs:
                file_exists = True
            elif file_path.exists() and file_path.is_file():
                file_exists = True
            
            if not file_exists:
                removed_files.append(filename)
                logger.info(f"Removing entry for missing file: {filename}")
            else:
                rows_to_keep.append(idx)
        
        if len(removed_files) == 0:
            return 0
        
        # Keep only rows where files exist
        master_df_updated = master_df.loc[rows_to_keep].reset_index(drop=True)
        self.save_master_sheet(master_df_updated)
        
        logger.info(f"Removed {len(removed_files)} entries for missing files: {', '.join(removed_files)}")
        return len(removed_files)

