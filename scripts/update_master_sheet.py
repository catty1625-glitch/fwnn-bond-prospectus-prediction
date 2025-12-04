#!/usr/bin/env python3
"""
Update master sheet with newly discovered PDF files.
"""

import sys
import os
import yaml
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.master_sheet import MasterSheetManager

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
    
    # Initialize manager
    manager = MasterSheetManager(master_sheet_path, prospectus_dir)
    
    try:
        # Remove entries for files that no longer exist
        num_removed = manager.remove_missing_files()
        
        if num_removed > 0:
            logger.info(f"Removed {num_removed} entries for missing files from master sheet")
        
        # Discover and add new files
        num_added = manager.add_new_files()
        
        if num_added > 0:
            logger.info(f"Added {num_added} new files to master sheet")
        else:
            logger.info("No new files to add")
        
        # Print summary
        master_df = manager.load_master_sheet()
        total_files = len(master_df) if len(master_df) > 0 else 0
        processed_files = len(master_df[master_df['processed'] == True]) if len(master_df) > 0 else 0
        
        logger.info(f"Master sheet summary: {total_files} total files, {processed_files} processed")
        
    except ValueError as e:
        # This is the expected error when no PDFs are found
        logger.error(str(e))
        print(str(e))
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error updating master sheet: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

