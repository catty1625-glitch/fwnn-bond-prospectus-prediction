#!/usr/bin/env python3
"""
Extract text and tables from PDF files listed in master sheet.
"""

import sys
import os
import yaml
import logging
from pathlib import Path
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.master_sheet import MasterSheetManager
from src.data.pdf_extractor import PDFExtractor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point."""
    # Load config
    config_path = Path(__file__).parent.parent / "config.yml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    data_config = config.get('data', {})
    master_sheet_path = data_config.get('master_sheet_path', './data/master_sheet.csv')
    prospectus_dir = data_config.get('prospectus_dir', './data/prospectuses')
    processed_dir = data_config.get('processed_dir', './data/processed')
    
    # Initialize managers
    manager = MasterSheetManager(master_sheet_path, prospectus_dir)
    extractor = PDFExtractor(
        output_text_dir=os.path.join(processed_dir, 'text'),
        output_tables_dir=os.path.join(processed_dir, 'tables')
    )
    
    # Load master sheet
    master_df = manager.load_master_sheet()
    
    if len(master_df) == 0:
        logger.warning("Master sheet is empty. Run update_master_sheet.py first.")
        return
    
    # Get unprocessed files
    unprocessed = master_df[master_df['processed'] != True]
    
    if len(unprocessed) == 0:
        logger.info("All files already processed.")
        return
    
    logger.info(f"Processing {len(unprocessed)} unprocessed files...")
    
    # Process each file
    for idx, row in unprocessed.iterrows():
        filename = row['filename']
        file_path = row['file_path']
        
        logger.info(f"Processing: {filename}")
        
        try:
            # Extract text and tables
            pdf_path = Path(file_path)
            if not pdf_path.exists():
                logger.warning(f"PDF file not found: {file_path}")
                manager.mark_as_processed(
                    filename,
                    text_path="",
                    tables_path="",
                    notes=f"Error: File not found"
                )
                continue
            
            output_filename = pdf_path.stem
            results = extractor.extract_all(pdf_path, output_filename)
            
            # Mark as processed
            manager.mark_as_processed(
                filename,
                text_path=results['text_path'],
                tables_path=results['tables_path'],
                notes="Extraction completed"
            )
            
            logger.info(f"✓ Completed: {filename}")
            
        except Exception as e:
            logger.error(f"Error processing {filename}: {e}")
            manager.mark_as_processed(
                filename,
                text_path="",
                tables_path="",
                notes=f"Error: {str(e)}"
            )
    
    logger.info("Extraction pipeline completed!")


if __name__ == "__main__":
    main()

