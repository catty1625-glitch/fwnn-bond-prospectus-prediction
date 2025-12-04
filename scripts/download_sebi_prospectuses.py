#!/usr/bin/env python3
"""
Download bond prospectus documents from SEBI website.

Downloads the first 50 "Debt Offer Document" and "Final Filed with ROC" documents
from SEBI's filing portal.
"""

import os
import sys
import time
import requests
from pathlib import Path
from urllib.parse import urljoin, urlparse, parse_qs
import urllib.parse
import logging
from bs4 import BeautifulSoup
import re

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SEBIProspectusDownloader:
    """Download prospectus documents from SEBI website."""
    
    def __init__(self, output_dir: str, max_downloads: int = 50):
        """
        Initialize downloader.
        
        Args:
            output_dir: Directory to save downloaded PDFs
            max_downloads: Maximum number of documents to download
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_downloads = max_downloads
        self.downloaded_count = 0
        
        # SEBI website base URL
        self.base_url = "https://www.sebi.gov.in"
        self.listing_url = "https://www.sebi.gov.in/sebiweb/home/HomeAction.do"
        
        # Session for maintaining cookies
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
    
    def get_document_list(self, page: int = 1) -> list:
        """
        Get list of documents from SEBI website.
        
        Args:
            page: Page number (1-indexed)
            
        Returns:
            List of document dictionaries with title, date, and URL
        """
        try:
            # Parameters for filtering: Debt Offer Document and Final filed with ROC
            # Based on the SEBI website structure
            params = {
                'doListing': 'yes',
                'sid': '3',
                'ssid': '17',
                'smid': '38',
                'department': '1',  # Department of Debt and Hybrid Securities
                'subSection': 'Debt Offer Document',
                'subSubSection': 'Final filed with ROC'
            }
            
            # Add page parameter if not first page
            if page > 1:
                params['page'] = str(page)
            
            logger.info(f"Fetching page {page} from SEBI website...")
            logger.debug(f"URL: {self.listing_url}")
            logger.debug(f"Params: {params}")
            
            response = self.session.get(self.listing_url, params=params, timeout=30)
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            documents = []
            
            # Method 1: Look for table with document listings (most reliable)
            # Based on the website structure, documents are in a table
            tables = soup.find_all('table')
            
            for table in tables:
                rows = table.find_all('tr')
                
                for row in rows[1:]:  # Skip header row
                    cells = row.find_all(['td', 'th'])
                    
                    if len(cells) >= 2:
                        # First cell usually contains date
                        date_text = cells[0].get_text(strip=True)
                        
                        # Second cell usually contains the document link
                        link_cell = cells[1]
                        link = link_cell.find('a', href=True)
                        
                        if link:
                            href = link.get('href', '')
                            title = link.get_text(strip=True)
                            
                            # Check if this looks like a prospectus document
                            if title and ('prospectus' in title.lower() or 'draft' in title.lower() or 
                                        'prospectus' in href.lower() or 'draft' in href.lower()):
                                full_url = urljoin(self.base_url, href)
                                
                                documents.append({
                                    'title': title,
                                    'date': date_text if date_text else "Unknown",
                                    'url': full_url,
                                    'href': href
                                })
            
            # Method 2: Look for all links with prospectus/draft in href (fallback)
            if not documents:
                logger.info("Table method found no documents, trying link-based method...")
                links = soup.find_all('a', href=True)
                
                for link in links:
                    href = link.get('href', '')
                    text = link.get_text(strip=True)
                    
                    # Check if this is a prospectus document link
                    if ('prospectus' in href.lower() or 'draft' in href.lower()) and 'html' in href.lower():
                        full_url = urljoin(self.base_url, href)
                        date = self._extract_date_from_context(link)
                        
                        documents.append({
                            'title': text or 'Untitled',
                            'date': date,
                            'url': full_url,
                            'href': href
                        })
            
            # Remove duplicates based on URL
            seen_urls = set()
            unique_docs = []
            for doc in documents:
                # Normalize URL for comparison
                normalized_url = doc['url'].split('?')[0]  # Remove query params
                if normalized_url not in seen_urls:
                    seen_urls.add(normalized_url)
                    unique_docs.append(doc)
            
            logger.info(f"Found {len(unique_docs)} unique documents on page {page}")
            return unique_docs
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Network error fetching document list: {e}")
            return []
        except Exception as e:
            logger.error(f"Error fetching document list: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return []
    
    def _extract_date_from_context(self, element) -> str:
        """Extract date from HTML element context."""
        # Try to find date in parent or sibling elements
        parent = element.parent
        if parent:
            text = parent.get_text()
            # Look for date pattern
            date_match = re.search(r'(\w{3}\s+\d{1,2},\s+\d{4})', text)
            if date_match:
                return date_match.group(1)
        return "Unknown"
    
    def get_pdf_url_from_page(self, document_url: str) -> str:
        """
        Extract PDF download URL from SEBI document page.
        
        SEBI pages contain an iframe with the actual PDF URL in the format:
        <iframe src='../../../web/?file=https://www.sebi.gov.in/sebi_data/attachdocs/.../filename.pdf'>
        
        Args:
            document_url: URL of the document page
            
        Returns:
            PDF download URL or None
        """
        try:
            logger.debug(f"Fetching document page: {document_url}")
            response = self.session.get(document_url, timeout=30)
            response.raise_for_status()
            
            # Check if response is already a PDF
            content_type = response.headers.get('Content-Type', '').lower()
            if 'application/pdf' in content_type:
                logger.debug("Response is already a PDF")
                return document_url
            
            # Check first bytes for PDF magic number
            if response.content[:4] == b'%PDF':
                logger.debug("Response content is PDF")
                return document_url
            
            # Parse HTML to find PDF URL in iframe
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Method 1: Look for iframe with PDF URL (SEBI's pattern)
            iframes = soup.find_all('iframe')
            for iframe in iframes:
                src = iframe.get('src', '')
                if not src:
                    continue
                
                # SEBI pattern: iframe src contains 'file=' parameter with PDF URL
                if 'file=' in src:
                    # Extract the file parameter value
                    # Handle both relative and absolute URLs
                    if src.startswith('http'):
                        parsed = urllib.parse.urlparse(src)
                        params = urllib.parse.parse_qs(parsed.query)
                    else:
                        # Relative URL, need to construct full URL first
                        full_iframe_url = urljoin(document_url, src)
                        parsed = urllib.parse.urlparse(full_iframe_url)
                        params = urllib.parse.parse_qs(parsed.query)
                    
                    if 'file' in params:
                        pdf_url = params['file'][0]
                        logger.info(f"Found PDF URL in iframe: {pdf_url}")
                        return pdf_url
                
                # Also check if src directly contains .pdf
                if '.pdf' in src.lower():
                    # Extract PDF URL from src
                    if 'file=' in src:
                        pdf_url = src.split('file=')[1].split('&')[0].split("'")[0].split('"')[0]
                        if pdf_url.startswith('http'):
                            logger.info(f"Found PDF URL: {pdf_url}")
                            return pdf_url
                    elif src.startswith('http') and src.endswith('.pdf'):
                        logger.info(f"Found direct PDF URL in iframe: {src}")
                        return src
            
            # Method 2: Look for direct PDF links in <a> tags
            for link in soup.find_all('a', href=True):
                href = link.get('href', '')
                if href.lower().endswith('.pdf'):
                    full_url = urljoin(self.base_url, href)
                    logger.info(f"Found PDF link: {full_url}")
                    return full_url
            
            # Method 3: Search in script tags for PDF URLs
            scripts = soup.find_all('script')
            for script in scripts:
                if script.string:
                    # Look for PDF URL patterns in JavaScript
                    pdf_patterns = [
                        r'["\'](https?://[^"\']*\.pdf[^"\']*)["\']',
                        r'file\s*[:=]\s*["\']([^"\']*\.pdf[^"\']*)["\']',
                        r'url\s*[:=]\s*["\']([^"\']*\.pdf[^"\']*)["\']',
                        r'sebi\.gov\.in[^"\']*\.pdf',
                    ]
                    for pattern in pdf_patterns:
                        matches = re.findall(pattern, script.string, re.IGNORECASE)
                        for match in matches:
                            if match.startswith('http'):
                                logger.info(f"Found PDF URL in script: {match}")
                                return match
            
            # Method 4: Try to extract from iframe src attribute directly (regex)
            iframe_srcs = [iframe.get('src', '') for iframe in iframes if iframe.get('src')]
            for src in iframe_srcs:
                # Look for URL pattern: https://www.sebi.gov.in/sebi_data/attachdocs/...
                pdf_match = re.search(r'https?://[^"\'>\s]+\.pdf', src)
                if pdf_match:
                    pdf_url = pdf_match.group(0)
                    logger.info(f"Extracted PDF URL from iframe src: {pdf_url}")
                    return pdf_url
            
            logger.warning(f"Could not find PDF URL in page: {document_url}")
            return None
            
        except requests.exceptions.RequestException as e:
            logger.warning(f"Network error extracting PDF URL from {document_url}: {e}")
            return None
        except Exception as e:
            logger.warning(f"Error extracting PDF URL from {document_url}: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return None
    
    def download_pdf(self, pdf_url: str, filename: str) -> bool:
        """
        Download PDF file.
        
        Args:
            pdf_url: URL of the PDF file
            filename: Local filename to save
            
        Returns:
            True if successful, False otherwise
        """
        try:
            output_path = self.output_dir / filename
            
            # Skip if already exists
            if output_path.exists():
                logger.info(f"File already exists: {filename}")
                return True
            
            logger.info(f"Downloading PDF from: {pdf_url}")
            logger.info(f"Saving as: {filename}")
            
            response = self.session.get(pdf_url, timeout=60, stream=True)
            response.raise_for_status()
            
            # Verify it's actually a PDF
            content_type = response.headers.get('Content-Type', '').lower()
            is_pdf = False
            
            # Check content type
            if 'application/pdf' in content_type:
                is_pdf = True
            # Check first bytes for PDF magic number
            elif response.content[:4] == b'%PDF':
                is_pdf = True
            else:
                # Read first bytes to check
                first_bytes = response.content[:4] if len(response.content) >= 4 else b''
                if first_bytes == b'%PDF':
                    is_pdf = True
            
            if not is_pdf:
                logger.warning(f"Warning: File doesn't appear to be a PDF (Content-Type: {content_type})")
                # Still try to download, might be a valid PDF with wrong headers
            
            # Save file
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            
            file_size = output_path.stat().st_size
            
            # Verify it's a valid PDF
            with open(output_path, 'rb') as f:
                first_bytes = f.read(4)
                if first_bytes != b'%PDF':
                    logger.error(f"Downloaded file is not a valid PDF: {filename}")
                    output_path.unlink()
                    return False
            
            if file_size < 1000:  # Less than 1KB is probably not a valid PDF
                logger.warning(f"Downloaded file is very small ({file_size} bytes): {filename}")
                output_path.unlink()
                return False
            
            logger.info(f"✓ Successfully downloaded PDF: {filename} ({file_size:,} bytes)")
            return True
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Network error downloading {filename}: {e}")
            return False
        except Exception as e:
            logger.error(f"Error downloading {filename}: {e}")
            return False
    
    def sanitize_filename(self, title: str, date: str = "") -> str:
        """
        Create a safe filename from document title.
        
        Args:
            title: Document title
            date: Document date
            
        Returns:
            Sanitized filename
        """
        # Remove invalid characters
        filename = re.sub(r'[<>:"/\\|?*]', '_', title)
        filename = re.sub(r'\s+', '_', filename)
        filename = filename.strip('_')
        
        # Add date if available
        if date and date != "Unknown":
            date_clean = re.sub(r'[^\w-]', '_', date)
            filename = f"{date_clean}_{filename}"
        
        # Limit length
        if len(filename) > 200:
            filename = filename[:200]
        
        # Ensure .pdf extension
        if not filename.lower().endswith('.pdf'):
            filename += '.pdf'
        
        return filename
    
    def validate_pdf(self, pdf_path: Path) -> bool:
        """
        Validate if a file is a valid PDF.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            True if valid PDF, False otherwise
        """
        try:
            if not pdf_path.exists():
                return False
            
            # Check file size (should be at least 1KB)
            file_size = pdf_path.stat().st_size
            if file_size < 1000:
                logger.warning(f"File too small ({file_size} bytes): {pdf_path.name}")
                return False
            
            # Check PDF magic number (%PDF)
            with open(pdf_path, 'rb') as f:
                first_bytes = f.read(4)
                if first_bytes != b'%PDF':
                    logger.warning(f"Invalid PDF header: {pdf_path.name}")
                    return False
                
                # Try to read more to ensure it's not corrupted
                # Check for PDF structure indicators
                f.seek(0)
                content = f.read(min(1024, file_size))
                
                # Check for PDF version and basic structure
                if b'PDF-' not in content[:100]:
                    logger.warning(f"Missing PDF version marker: {pdf_path.name}")
                    return False
                
                # Try to open with pdfplumber to verify it's parseable
                try:
                    import pdfplumber
                    with pdfplumber.open(pdf_path) as pdf:
                        if len(pdf.pages) == 0:
                            logger.warning(f"PDF has no pages: {pdf_path.name}")
                            return False
                except Exception as e:
                    logger.warning(f"PDF cannot be parsed: {pdf_path.name} - {e}")
                    return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error validating PDF {pdf_path.name}: {e}")
            return False
    
    def validate_and_cleanup_pdfs(self):
        """
        Validate all PDFs in the output directory and delete invalid ones.
        """
        if not self.output_dir.exists():
            logger.warning("Output directory does not exist")
            return
        
        pdf_files = list(self.output_dir.glob("*.pdf"))
        
        if len(pdf_files) == 0:
            logger.info("No PDF files found to validate")
            return
        
        logger.info(f"Validating {len(pdf_files)} PDF files...")
        
        valid_count = 0
        invalid_count = 0
        deleted_files = []
        
        for pdf_path in pdf_files:
            if self.validate_pdf(pdf_path):
                valid_count += 1
                logger.debug(f"✓ Valid: {pdf_path.name}")
            else:
                invalid_count += 1
                logger.warning(f"✗ Invalid: {pdf_path.name} - deleting...")
                try:
                    pdf_path.unlink()
                    deleted_files.append(pdf_path.name)
                    logger.info(f"  Deleted: {pdf_path.name}")
                except Exception as e:
                    logger.error(f"  Failed to delete {pdf_path.name}: {e}")
        
        logger.info(f"\nValidation complete:")
        logger.info(f"  Valid PDFs: {valid_count}")
        logger.info(f"  Invalid PDFs deleted: {invalid_count}")
        if deleted_files:
            logger.info(f"  Deleted files: {', '.join(deleted_files)}")
        
        # Update downloaded count to reflect only valid PDFs
        self.downloaded_count = valid_count
    
    def count_valid_pdfs(self) -> int:
        """Count currently valid PDFs in output directory."""
        if not self.output_dir.exists():
            return 0
        
        pdf_files = list(self.output_dir.glob("*.pdf"))
        valid_count = 0
        
        for pdf_path in pdf_files:
            if self.validate_pdf(pdf_path):
                valid_count += 1
        
        return valid_count
    
    def run(self):
        """Run the download process."""
        logger.info(f"Starting download of up to {self.max_downloads} prospectus documents...")
        logger.info(f"Output directory: {self.output_dir}")
        
        # Count existing valid PDFs
        existing_valid = self.count_valid_pdfs()
        logger.info(f"Found {existing_valid} existing valid PDFs")
        
        # Calculate how many more we need
        needed = max(0, self.max_downloads - existing_valid)
        if needed == 0:
            logger.info(f"Already have {existing_valid} valid PDFs. Target reached!")
            return
        
        logger.info(f"Need to download {needed} more valid PDFs")
        
        all_documents = []
        page = 1
        max_pages = 20  # Increased to search more pages
        doc_index = 0
        
        # Collect documents from multiple pages
        while len(all_documents) < needed * 3 and page <= max_pages:  # Get extra to account for failures
            documents = self.get_document_list(page)
            
            if not documents:
                logger.info("No more documents found.")
                break
            
            all_documents.extend(documents)
            page += 1
            
            # Small delay to be respectful
            time.sleep(1)
        
        logger.info(f"Found {len(all_documents)} documents to try")
        
        # Download each document until we have enough valid PDFs
        for idx, doc in enumerate(all_documents, 1):
            current_valid = self.count_valid_pdfs()
            if current_valid >= self.max_downloads:
                logger.info(f"\nReached target of {self.max_downloads} valid PDFs!")
                break
            
            logger.info(f"\n[{idx}/{len(all_documents)}] Processing: {doc['title']}")
            logger.info(f"Current valid PDFs: {current_valid}/{self.max_downloads}")
            
            # Get PDF URL
            pdf_url = self.get_pdf_url_from_page(doc['url'])
            
            if not pdf_url:
                logger.error(f"Could not find PDF URL for: {doc['title']}")
                logger.error(f"Skipping this document. URL was: {doc['url']}")
                continue
            
            # Create filename
            filename = self.sanitize_filename(doc['title'], doc['date'])
            
            # Skip if already exists and is valid
            output_path = self.output_dir / filename
            if output_path.exists() and self.validate_pdf(output_path):
                logger.info(f"File already exists and is valid: {filename}")
                continue
            
            # Download
            if self.download_pdf(pdf_url, filename):
                self.downloaded_count += 1
            
            # Be respectful with delays
            time.sleep(2)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Download complete!")
        logger.info(f"Successfully downloaded: {self.downloaded_count} documents")
        logger.info(f"Saved to: {self.output_dir}")
        logger.info(f"{'='*60}")
        
        # Validate and clean up invalid PDFs
        logger.info("\nValidating downloaded PDFs...")
        self.validate_and_cleanup_pdfs()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Download bond prospectus documents from SEBI website'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./data/prospectuses',
        help='Directory to save downloaded PDFs (default: ./data/prospectuses)'
    )
    parser.add_argument(
        '--max-downloads',
        type=int,
        default=50,
        help='Maximum number of documents to download (default: 50)'
    )
    
    args = parser.parse_args()
    
    # Resolve output directory relative to project root
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    output_dir = project_root / args.output_dir
    
    downloader = SEBIProspectusDownloader(
        output_dir=str(output_dir),
        max_downloads=args.max_downloads
    )
    
    try:
        downloader.run()
    except KeyboardInterrupt:
        logger.info("\nDownload interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

