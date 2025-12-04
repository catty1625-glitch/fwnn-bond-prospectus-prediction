"""
PDF extraction module for text and tables.
"""

import os
import pdfplumber
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
import logging
from bs4 import BeautifulSoup
import re

logger = logging.getLogger(__name__)


class PDFExtractor:
    """Extracts text and tables from PDF files."""
    
    def __init__(self, output_text_dir: str, output_tables_dir: str):
        """
        Initialize PDF extractor.
        
        Args:
            output_text_dir: Directory for extracted text files
            output_tables_dir: Directory for extracted table files
        """
        self.output_text_dir = Path(output_text_dir)
        self.output_tables_dir = Path(output_tables_dir)
        
        # Create output directories
        self.output_text_dir.mkdir(parents=True, exist_ok=True)
        self.output_tables_dir.mkdir(parents=True, exist_ok=True)
    
    def _is_html_file(self, file_path: Path) -> bool:
        """Check if file is HTML."""
        try:
            with open(file_path, 'rb') as f:
                first_bytes = f.read(1024)
                # Check for HTML markers
                if b'<!DOCTYPE' in first_bytes or b'<html' in first_bytes.lower():
                    return True
            return False
        except:
            return False
    
    def _extract_text_from_html(self, html_path: Path) -> str:
        """
        Extract text from HTML file (PDF.js viewer or regular HTML).
        
        Args:
            html_path: Path to HTML file
            
        Returns:
            Extracted text
        """
        try:
            with open(html_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            soup = BeautifulSoup(content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style", "meta", "link", "noscript"]):
                script.decompose()
            
            # Try to find PDF URL in the HTML (for PDF.js viewers)
            pdf_url = None
            
            # Look for PDF URL in script tags
            scripts = soup.find_all('script')
            for script in scripts:
                if script.string:
                    # Look for PDF URL patterns
                    url_patterns = [
                        r'["\']([^"\']*\.pdf[^"\']*)["\']',
                        r'url\s*[:=]\s*["\']([^"\']*\.pdf[^"\']*)["\']',
                        r'file\s*[:=]\s*["\']([^"\']*\.pdf[^"\']*)["\']',
                        r'getDocument\s*\(["\']([^"\']*\.pdf[^"\']*)["\']',
                    ]
                    for pattern in url_patterns:
                        matches = re.findall(pattern, script.string, re.IGNORECASE)
                        if matches:
                            pdf_url = matches[0]
                            logger.info(f"Found potential PDF URL in HTML: {pdf_url}")
                            break
                if pdf_url:
                    break
            
            # Extract visible text from HTML
            text = soup.get_text(separator='\n', strip=True)
            
            # Clean up text
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            # Remove very short lines that are likely navigation/UI elements
            lines = [line for line in lines if len(line) > 3]
            
            # Add note about PDF URL if found
            if pdf_url:
                lines.insert(0, f"Note: PDF URL found in HTML: {pdf_url}")
            
            return '\n'.join(lines)
            
        except Exception as e:
            logger.error(f"Error extracting text from HTML: {e}")
            return f"Error extracting text from HTML: {str(e)}"
    
    def extract_text(self, pdf_path: Path, output_filename: str) -> str:
        """
        Extract all text from PDF or HTML and save as markdown.
        
        Args:
            pdf_path: Path to PDF or HTML file
            output_filename: Base filename for output (without extension)
            
        Returns:
            Path to saved text file
        """
        output_path = self.output_text_dir / f"{output_filename}_text.md"
        
        try:
            # Check if file is HTML
            if self._is_html_file(pdf_path):
                logger.info(f"Detected HTML file, extracting text from HTML: {pdf_path}")
                text = self._extract_text_from_html(pdf_path)
                
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(f"# Extracted from HTML Viewer\n\n{text}\n")
                
                logger.info(f"Extracted text from HTML saved to {output_path}")
                return str(output_path)
            
            # Try as PDF
            all_text = []
            
            with pdfplumber.open(pdf_path) as pdf:
                logger.info(f"Extracting text from {len(pdf.pages)} pages")
                
                for i, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if text:
                        all_text.append(f"# Page {i}\n\n{text}\n")
            
            # Save as markdown
            full_text = "\n".join(all_text)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(full_text)
            
            logger.info(f"Extracted text saved to {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"Error extracting text from {pdf_path}: {e}")
            # Try HTML extraction as fallback
            if self._is_html_file(pdf_path):
                try:
                    text = self._extract_text_from_html(pdf_path)
                    with open(output_path, 'w', encoding='utf-8') as f:
                        f.write(f"# Extracted from HTML (fallback)\n\n{text}\n")
                    logger.info(f"Extracted text from HTML (fallback) saved to {output_path}")
                    return str(output_path)
                except:
                    pass
            
            # Create empty file on error
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(f"# Error extracting text\n\nError: {str(e)}\n")
            return str(output_path)
    
    def _extract_tables_from_html(self, html_path: Path) -> int:
        """
        Extract tables from HTML file.
        
        Args:
            html_path: Path to HTML file
            
        Returns:
            Number of tables extracted
        """
        try:
            with open(html_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            soup = BeautifulSoup(content, 'html.parser')
            tables = soup.find_all('table')
            
            return len(tables)
        except:
            return 0
    
    def extract_tables(self, pdf_path: Path, output_filename: str) -> str:
        """
        Extract tables from PDF or HTML and save as CSV files.
        
        Args:
            pdf_path: Path to PDF or HTML file
            output_filename: Base filename for output (without extension)
            
        Returns:
            Path to directory containing extracted tables
        """
        tables_dir = self.output_tables_dir / output_filename
        tables_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            table_count = 0
            
            # Check if file is HTML
            if self._is_html_file(pdf_path):
                logger.info(f"Detected HTML file, extracting tables from HTML: {pdf_path}")
                try:
                    with open(pdf_path, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                    
                    soup = BeautifulSoup(content, 'html.parser')
                    html_tables = soup.find_all('table')
                    
                    for i, table in enumerate(html_tables, 1):
                        try:
                            # Extract table data
                            rows = []
                            for tr in table.find_all('tr'):
                                cells = [td.get_text(strip=True) for td in tr.find_all(['td', 'th'])]
                                if cells:
                                    rows.append(cells)
                            
                            if rows:
                                # Convert to DataFrame
                                df = pd.DataFrame(rows[1:], columns=rows[0] if rows else None)
                                
                                # Save as CSV
                                table_path = tables_dir / f"table_html_{i}.csv"
                                df.to_csv(table_path, index=False)
                                table_count += 1
                        except Exception as e:
                            logger.warning(f"Error extracting HTML table {i}: {e}")
                    
                    logger.info(f"Extracted {table_count} tables from HTML")
                except Exception as e:
                    logger.warning(f"Error extracting tables from HTML: {e}")
                
                # Create summary
                summary_path = tables_dir / "_tables_summary.txt"
                with open(summary_path, 'w') as f:
                    f.write(f"Total tables extracted: {table_count}\n")
                    f.write(f"Source: {pdf_path}\n")
                    f.write(f"Note: Extracted from HTML viewer page\n")
                
                return str(tables_dir)
            
            # Try as PDF
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages, 1):
                    tables = page.extract_tables()
                    
                    for j, table in enumerate(tables, 1):
                        if table and len(table) > 0:
                            # Convert to DataFrame
                            df = pd.DataFrame(table[1:], columns=table[0] if table[0] else None)
                            
                            # Save as CSV
                            table_path = tables_dir / f"table_{i}_{j}.csv"
                            df.to_csv(table_path, index=False)
                            table_count += 1
            
            # If no tables found with pdfplumber, try camelot
            if table_count == 0:
                try:
                    import camelot
                    tables = camelot.read_pdf(str(pdf_path), pages='all')
                    
                    for i, table in enumerate(tables, 1):
                        table_path = tables_dir / f"table_camelot_{i}.csv"
                        table.df.to_csv(table_path, index=False)
                        table_count += 1
                        
                except ImportError:
                    logger.warning("camelot-py not available, skipping camelot extraction")
                except Exception as e:
                    logger.warning(f"Error with camelot extraction: {e}")
            
            logger.info(f"Extracted {table_count} tables from {pdf_path}")
            
            # Create a summary file listing all tables
            summary_path = tables_dir / "_tables_summary.txt"
            with open(summary_path, 'w') as f:
                f.write(f"Total tables extracted: {table_count}\n")
                f.write(f"Source PDF: {pdf_path}\n")
            
            return str(tables_dir)
            
        except Exception as e:
            logger.error(f"Error extracting tables from {pdf_path}: {e}")
            # Try HTML extraction as fallback
            if self._is_html_file(pdf_path):
                try:
                    table_count = self._extract_tables_from_html(pdf_path)
                    if table_count > 0:
                        logger.info(f"Extracted {table_count} tables from HTML (fallback)")
                except:
                    pass
            
            # Create error note
            error_path = tables_dir / "_extraction_error.txt"
            with open(error_path, 'w') as f:
                f.write(f"Error extracting tables: {str(e)}\n")
            return str(tables_dir)
    
    def extract_all(self, pdf_path: Path, output_filename: str) -> Dict[str, str]:
        """
        Extract both text and tables from PDF.
        
        Args:
            pdf_path: Path to PDF file
            output_filename: Base filename for output (without extension)
            
        Returns:
            Dictionary with 'text_path' and 'tables_path'
        """
        text_path = self.extract_text(pdf_path, output_filename)
        tables_path = self.extract_tables(pdf_path, output_filename)
        
        return {
            'text_path': text_path,
            'tables_path': tables_path
        }

