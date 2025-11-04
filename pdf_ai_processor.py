

import pdfplumber
import PyPDF2
import fitz  # PyMuPDF
import re
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import json
from dataclasses import dataclass, asdict
import spacy
from PIL import Image
import io
import pdf2image
import numpy as np
import cv2
from urllib.parse import urlparse


def sanitize_for_console(text: str) -> str:
    try:
        # Try to encode/decode to filter out problematic characters
        return text.encode('ascii', 'ignore').decode('ascii')
    except:
        # If that fails, filter out non-printable characters manually
        return ''.join(char for char in text if char.isprintable())


@dataclass
class PDFMetadata:
   
    title: Optional[str] = None
    author: Optional[str] = None
    subject: Optional[str] = None
    creator: Optional[str] = None
    producer: Optional[str] = None
    creation_date: Optional[str] = None
    modification_date: Optional[str] = None
    page_count: int = 0
    file_size: int = 0
    
    
@dataclass
class PDFFormatting:
    layout_type: str  # "single_column", "two_column", "resume", "unknown"
    has_images: bool = False
    image_count: int = 0
    has_tables: bool = False
    table_count: int = 0
    has_urls: bool = False
    url_count: int = 0
    font_variations: List[str] = None
    estimated_line_count: int = 0
    
    def __post_init__(self):
        if self.font_variations is None:
            self.font_variations = []


@dataclass
class NERResult:
    nouns: List[str] = None
    pronouns: List[str] = None
    named_entities: Dict[str, List[str]] = None  # entity_type -> [entities]
    
    def __post_init__(self):
        if self.nouns is None:
            self.nouns = []
        if self.pronouns is None:
            self.pronouns = []
        if self.named_entities is None:
            self.named_entities = {}


@dataclass
class PDFExtractionResult:
    metadata: PDFMetadata
    content: str
    formatting: PDFFormatting
    ner_results: NERResult
    images: List[Dict[str, Any]] = None
    urls: List[str] = None
    tables: List[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.images is None:
            self.images = []
        if self.urls is None:
            self.urls = []
        if self.tables is None:
            self.tables = []


class PDFAIProcessor:
    def __init__(self, nlp_model: Optional[str] = None):
  
        self.nlp_model_name = nlp_model or "en_core_web_sm"
        try:
            self.nlp = spacy.load(self.nlp_model_name)
            print(f"[OK] Loaded spaCy model: {self.nlp_model_name}")
        except OSError:
            print(f"[WARNING] Could not load spaCy model {self.nlp_model_name}")
            print("Run: python setup_spacy.py or python -m spacy download en_core_web_sm")
            self.nlp = None
        
        # Pronouns list
        self.pronouns = {
            'i', 'me', 'my', 'myself', 'mine',
            'you', 'your', 'yours', 'yourself', 'yourselves',
            'he', 'him', 'his', 'himself',
            'she', 'her', 'hers', 'herself',
            'it', 'its', 'itself',
            'we', 'us', 'our', 'ours', 'ourselves',
            'they', 'them', 'their', 'theirs', 'themselves',
            'this', 'that', 'these', 'those'
        }
    
        # Column detection configuration
        self.min_central_gap_ratio = 0.1  # at least 10% page width gap between columns
        self.min_column_share = 0.25      # each column should contain >=25% of words
    
    def _compute_column_threshold(self, page: fitz.Page) -> Optional[float]:
      
        words = page.get_text("words")
        if not words or len(words) < 20:
            return None

        page_width = float(page.rect.width)
        centers = sorted([(w[0] + w[2]) / 2.0 for w in words])
        # Only consider centers within 10%..90% of width to avoid margins
        centers = [c for c in centers if 0.1 * page_width <= c <= 0.9 * page_width]
        if len(centers) < 20:
            return None

        # Find largest consecutive gap between centers to propose a split
        largest_gap = 0.0
        threshold = None
        for i in range(1, len(centers)):
            gap = centers[i] - centers[i - 1]
            if gap > largest_gap:
                largest_gap = gap
                threshold = (centers[i] + centers[i - 1]) / 2.0

        if threshold is None:
            return None

        # Validate gap significance
        if largest_gap < self.min_central_gap_ratio * page_width:
            return None

        # Validate both sides have enough words
        left_count = sum(1 for c in centers if c < threshold)
        right_count = sum(1 for c in centers if c >= threshold)
        total = len(centers)
        if total == 0:
            return None
        if (left_count / total) < self.min_column_share:
            return None
        if (right_count / total) < self.min_column_share:
            return None

        return threshold

    def _extract_page_text_two_columns(self, page: fitz.Page, threshold: float) -> str:
        words = page.get_text("words")
        if not words:
            return page.get_text()

        # words: [x0,y0,x1,y1, word, block_no, line_no, word_no]
        left_words = [w for w in words if (w[0] + w[2]) / 2.0 < threshold]
        right_words = [w for w in words if (w[0] + w[2]) / 2.0 >= threshold]

        def words_to_text(ws: List[List[Any]]) -> str:
            if not ws:
                return ""
            # Sort by y, then x
            ws_sorted = sorted(ws, key=lambda w: (round(w[1], 1), w[0]))
            lines: List[List[str]] = []
            current_y = None
            current_line: List[Tuple[float, str]] = []
            for w in ws_sorted:
                y = round(w[1], 1)
                if current_y is None or abs(y - current_y) > 1.0:
                    if current_line:
                        # sort current line by x and join
                        current_line.sort(key=lambda t: t[0])
                        lines.append(" ".join(token for _, token in current_line))
                    current_line = [(w[0], w[4])]
                    current_y = y
                else:
                    current_line.append((w[0], w[4]))
            if current_line:
                current_line.sort(key=lambda t: t[0])
                lines.append(" ".join(token for _, token in current_line))
            return "\n".join(lines)

        left_text = words_to_text(left_words)
        right_text = words_to_text(right_words)
        return (left_text + "\n\n" + right_text).strip()

    def extract_metadata(self, pdf_path: str) -> PDFMetadata:
    
        metadata = PDFMetadata()
        
        try:
            # Using PyPDF2
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                meta = pdf_reader.metadata
                
                metadata.title = meta.get('/Title', '')
                metadata.author = meta.get('/Author', '')
                metadata.subject = meta.get('/Subject', '')
                metadata.creator = meta.get('/Creator', '')
                metadata.producer = meta.get('/Producer', '')
                metadata.creation_date = str(meta.get('/CreationDate', ''))
                metadata.modification_date = str(meta.get('/ModDate', ''))
                metadata.page_count = len(pdf_reader.pages)
                metadata.file_size = Path(pdf_path).stat().st_size
                
        except Exception as e:
            print(f"[WARNING] Error extracting metadata: {e}")
        
        return metadata
    
    def extract_content(self, pdf_path: str) -> str:
    
        content = []

        try:
            # Use PyMuPDF words-based extraction to better respect columns
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                threshold = self._compute_column_threshold(page)
                if threshold is not None:
                    page_text = self._extract_page_text_two_columns(page, threshold)
                else:
                    # Default reading order
                    page_text = page.get_text()
                if page_text:
                    content.append(page_text)
            doc.close()
        except Exception as e:
            print(f"[WARNING] Error extracting content with PyMuPDF: {e}")
            # Fallback to pdfplumber simple extraction
            try:
                with pdfplumber.open(pdf_path) as pdf:
                    for page in pdf.pages:
                        text = page.extract_text()
                        if text:
                            content.append(text)
            except Exception as e2:
                print(f"[WARNING] Error extracting content with pdfplumber: {e2}")

        return '\n\n'.join(content)
    
    def detect_urls_from_text(self, text: str) -> List[str]:
  
        # Comprehensive URL regex pattern
        url_pattern = r'(https?://[^\s<>"{}|\\^`\[\]]+|www\.[^\s<>"{}|\\^`\[\]]+|ftp://[^\s<>"{}|\\^`\[\]]+)'
        
        urls = re.findall(url_pattern, text, re.IGNORECASE)
        
        # Clean and normalize URLs
        cleaned_urls = []
        for url in urls:
            # Remove trailing punctuation
            url = url.rstrip('.,;:!?')
            # Add http:// if missing
            if url.startswith('www.'):
                url = 'http://' + url
            if url not in cleaned_urls:
                cleaned_urls.append(url)
        
        return cleaned_urls
    
    def detect_urls_from_hyperlinks(self, pdf_path: str) -> List[str]:
     
        urls = []
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Get all links on the page
                links = page.get_links()
                
                for link in links:
                    if 'uri' in link:
                        url = link['uri']
                        if url and url not in urls:
                            # Clean and normalize URL
                            url = url.rstrip('.,;:!?')
                            urls.append(url)
            
            doc.close()
            
        except Exception as e:
            print(f"[WARNING] Error extracting hyperlinks: {e}")
        
        return urls
    
    def detect_urls(self, text: str, pdf_path: Optional[str] = None) -> List[str]:
     
        # Get URLs from text
        text_urls = self.detect_urls_from_text(text)
        
        # Get URLs from hyperlinks
        hyperlink_urls = []
        if pdf_path:
            hyperlink_urls = self.detect_urls_from_hyperlinks(pdf_path)
        
        # Combine and deduplicate
        all_urls = text_urls + hyperlink_urls
        unique_urls = []
        
        for url in all_urls:
            if url not in unique_urls:
                unique_urls.append(url)
        
        return unique_urls
    
    def detect_images(self, pdf_path: str) -> List[Dict[str, Any]]:
   
        images = []
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images(full=True)
                
                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    
                    image_info = {
                        'page': page_num + 1,
                        'index': img_index,
                        'width': base_image['width'],
                        'height': base_image['height'],
                        'colorspace': base_image['colorspace'],
                        'format': base_image['ext'],
                        'size_bytes': len(base_image['image'])
                    }
                    images.append(image_info)
            
            doc.close()
            
        except Exception as e:
            print(f"[WARNING] Error detecting images: {e}")
        
        return images
    
    def extract_tables(self, pdf_path: str) -> List[Dict[str, Any]]:
     
        tables = []
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_tables = page.extract_tables()
                    
                    for table_idx, table in enumerate(page_tables):
                        if table:
                            table_info = {
                                'page': page_num + 1,
                                'table_index': table_idx,
                                'rows': len(table),
                                'columns': len(table[0]) if table else 0,
                                'data': table
                            }
                            tables.append(table_info)
                            
        except Exception as e:
            print(f"[WARNING] Error extracting tables: {e}")
        
        return tables
    
    def detect_formatting(self, pdf_path: str, text: str) -> PDFFormatting:
      
        formatting = PDFFormatting(
            layout_type="unknown",
            has_images=False,
            image_count=0,
            has_tables=False,
            table_count=0,
            has_urls=False,
            url_count=0,
            estimated_line_count=len(text.split('\n'))
        )
        
        # Detect images
        images = self.detect_images(pdf_path)
        formatting.has_images = len(images) > 0
        formatting.image_count = len(images)
        
        # Detect tables
        tables = self.extract_tables(pdf_path)
        formatting.has_tables = len(tables) > 0
        formatting.table_count = len(tables)
        
        # Detect URLs
        urls = self.detect_urls(text, pdf_path)
        formatting.has_urls = len(urls) > 0
        formatting.url_count = len(urls)
        
        # Detect layout type
        try:
            doc = fitz.open(pdf_path)

            # First, detect strong two-column structure across first few pages
            two_column_votes = 0
            pages_checked = min(3, len(doc))
            for page_num in range(pages_checked):
                page = doc[page_num]
                threshold = self._compute_column_threshold(page)
                if threshold is not None:
                    two_column_votes += 1

            # Resume keyword heuristic (used only if not strongly two-column)
            resume_keywords = ['experience', 'education', 'skills', 'objective', 'summary', 
                               'qualification', 'achievement', 'contact', 'phone', 'email']
            text_lower = text.lower()
            resume_score = sum(1 for kw in resume_keywords if kw in text_lower)

            if two_column_votes >= max(1, pages_checked // 2):
                formatting.layout_type = "two_column"
            elif resume_score >= 3:
                formatting.layout_type = "resume"
            else:
                formatting.layout_type = "single_column"

            # Extract font variations
            fonts = set()
            for page_num in range(min(3, len(doc))):
                page = doc[page_num]
                blocks = page.get_text("dict")["blocks"]
                for block in blocks:
                    if "lines" in block:
                        for line in block["lines"]:
                            for span in line["spans"]:
                                fonts.add(span["font"])

            formatting.font_variations = sorted(list(fonts))
            doc.close()

        except Exception as e:
            print(f"[WARNING] Error detecting formatting: {e}")
        
        return formatting
    
    def perform_ner(self, text: str) -> NERResult:
      
        ner_result = NERResult()
        
        if self.nlp is None:
            print("[WARNING] NER skipped: spaCy model not loaded")
            return ner_result
        
        try:
            # Process text with spaCy
            doc = self.nlp(text)
            
            # Extract nouns (singular and plural)
            nouns = []
            pronouns = []
            named_entities = {}
            
            for token in doc:
                # Extract pronouns
                if token.text.lower() in self.pronouns:
                    pronouns.append(token.text)
                
                # Extract nouns
                if token.pos_ == "NOUN" or token.pos_ == "PROPN":
                    nouns.append(token.text)
            
            # Extract named entities
            for ent in doc.ents:
                entity_type = ent.label_
                if entity_type not in named_entities:
                    named_entities[entity_type] = []
                if ent.text not in named_entities[entity_type]:
                    named_entities[entity_type].append(ent.text)
            
            ner_result.nouns = list(set(nouns))
            ner_result.pronouns = list(set(pronouns))
            ner_result.named_entities = named_entities
            
        except Exception as e:
            print(f"[WARNING] Error performing NER: {e}")
        
        return ner_result
    
    def process_pdf(self, pdf_path: str) -> PDFExtractionResult:
  
        print(f"\n{'='*60}")
        print(f"Processing PDF: {pdf_path}")
        print(f"{'='*60}")
        
        # Extract metadata
        print("\n1. Extracting metadata...")
        metadata = self.extract_metadata(pdf_path)
        print(f"   [OK] Pages: {metadata.page_count}, Size: {metadata.file_size} bytes")
        
        # Extract content
        print("\n2. Extracting content...")
        content = self.extract_content(pdf_path)
        print(f"   [OK] Content length: {len(content)} characters")
        
        # Detect URLs
        print("\n3. Detecting URLs...")
        urls = self.detect_urls(content, pdf_path)
        print(f"   [OK] Found {len(urls)} URLs")
        
        # Detect images
        print("\n4. Detecting images...")
        images = self.detect_images(pdf_path)
        print(f"   [OK] Found {len(images)} images")
        
        # Extract tables
        print("\n5. Extracting tables...")
        tables = self.extract_tables(pdf_path)
        print(f"   [OK] Found {len(tables)} tables")
        
        # Detect formatting
        print("\n6. Detecting formatting...")
        formatting = self.detect_formatting(pdf_path, content)
        print(f"   [OK] Layout: {formatting.layout_type}")
        print(f"   [OK] Images: {formatting.image_count}, Tables: {formatting.table_count}, URLs: {formatting.url_count}")
        
        # Perform NER
        print("\n7. Performing NER...")
        ner_results = self.perform_ner(content)
        print(f"   [OK] Nouns: {len(ner_results.nouns)}, Pronouns: {len(ner_results.pronouns)}")
        print(f"   [OK] Named Entities: {len(ner_results.named_entities)} types")
        
        # Create result object
        result = PDFExtractionResult(
            metadata=metadata,
            content=content,
            formatting=formatting,
            ner_results=ner_results,
            images=images,
            urls=urls,
            tables=tables
        )
        
        print(f"\n{'='*60}")
        print("[OK] Processing complete!")
        print(f"{'='*60}\n")
        
        return result
    
    def save_results(self, result: PDFExtractionResult, output_path: str, format: str = 'json'):
     
        if format.lower() == 'json':
            # Convert to JSON-serializable format
            result_dict = {
                'metadata': asdict(result.metadata),
                'content': result.content,
                'formatting': asdict(result.formatting),
                'ner_results': asdict(result.ner_results),
                'images': result.images,
                'urls': result.urls,
                'tables': result.tables
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result_dict, f, indent=2, ensure_ascii=False)
            
            print(f"[OK] Results saved to: {output_path}")
        
        elif format.lower() == 'text':
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write("="*80 + "\n")
                f.write("PDF EXTRACTION RESULTS\n")
                f.write("="*80 + "\n\n")
                
                # Metadata
                f.write("METADATA:\n")
                f.write("-"*80 + "\n")
                for key, value in asdict(result.metadata).items():
                    f.write(f"{key}: {value}\n")
                f.write("\n")
                
                # Formatting
                f.write("FORMATTING:\n")
                f.write("-"*80 + "\n")
                for key, value in asdict(result.formatting).items():
                    f.write(f"{key}: {value}\n")
                f.write("\n")
                
                # URLs
                f.write("URLS:\n")
                f.write("-"*80 + "\n")
                for url in result.urls:
                    f.write(f"- {url}\n")
                f.write("\n")
                
                # NER Results
                f.write("NER RESULTS:\n")
                f.write("-"*80 + "\n")
                f.write(f"Nouns ({len(result.ner_results.nouns)}):\n")
                for noun in result.ner_results.nouns[:50]:  # Limit display
                    f.write(f"- {noun}\n")
                f.write("\n")
                
                f.write(f"Pronouns ({len(result.ner_results.pronouns)}):\n")
                for pronoun in result.ner_results.pronouns:
                    f.write(f"- {pronoun}\n")
                f.write("\n")
                
                f.write("Named Entities:\n")
                for entity_type, entities in result.ner_results.named_entities.items():
                    f.write(f"  {entity_type}:\n")
                    for entity in entities[:10]:  # Limit display
                        f.write(f"    - {entity}\n")
                f.write("\n")
                
                # Content (first 500 chars)
                f.write("CONTENT (First 500 chars):\n")
                f.write("-"*80 + "\n")
                f.write(result.content[:500] + "...\n")
            
            print(f"[OK] Results saved to: {output_path}")
        
        else:
            print(f"[WARNING] Unsupported format: {format}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='AI-Powered PDF Content and Metadata Extractor')
    parser.add_argument('pdf_path', type=str, help='Path to PDF file')
    parser.add_argument('-o', '--output', type=str, help='Output file path')
    parser.add_argument('-f', '--format', type=str, choices=['json', 'text'], default='json',
                       help='Output format (json or text)')
    
    args = parser.parse_args()
    
    # Initialize processor
    processor = PDFAIProcessor()
    
    # Process PDF
    result = processor.process_pdf(args.pdf_path)
    
    # Save results
    if args.output:
        processor.save_results(result, args.output, args.format)
    else:
        # Print summary to console
        print("\n" + "="*80)
        print("EXTRACTION SUMMARY")
        print("="*80)
        
        print("\nMetadata:")
        print(f"  Title: {result.metadata.title}")
        print(f"  Author: {result.metadata.author}")
        print(f"  Pages: {result.metadata.page_count}")
        
        print("\nFormatting:")
        print(f"  Layout: {result.formatting.layout_type}")
        print(f"  Images: {result.formatting.image_count}")
        print(f"  Tables: {result.formatting.table_count}")
        print(f"  URLs: {result.formatting.url_count}")
        
        print("\nNER:")
        try:
            if result.ner_results.nouns:
                # Sanitize nouns for console display
                sanitized_nouns = [sanitize_for_console(n) for n in result.ner_results.nouns[:50]]
                nouns_str = ", ".join(sanitized_nouns)
                if len(result.ner_results.nouns) > 50:
                    nouns_str += f", ... ({len(result.ner_results.nouns)} total)"
                print(f"  Nouns ({len(result.ner_results.nouns)}): {nouns_str}")
            else:
                print(f"  Nouns: 0")
            
            if result.ner_results.pronouns:
                # Sanitize pronouns for console display
                sanitized_pronouns = [sanitize_for_console(p) for p in result.ner_results.pronouns]
                pronouns_str = ", ".join(sanitized_pronouns)
                print(f"  Pronouns ({len(result.ner_results.pronouns)}): {pronouns_str}")
            else:
                print(f"  Pronouns: 0")
            
            if result.ner_results.named_entities:
                print(f"  Entity Types: {len(result.ner_results.named_entities)}")
                for entity_type, entities in result.ner_results.named_entities.items():
                    # Sanitize entities for console display
                    sanitized_entities = [sanitize_for_console(e) for e in entities[:10]]
                    entities_str = ", ".join(sanitized_entities)
                    if len(entities) > 10:
                        entities_str += f", ... ({len(entities)} total)"
                    print(f"    {entity_type}: {entities_str}")
            else:
                print(f"  Entity Types: 0")
        except Exception:
            # Fallback for any encoding issues
            print(f"  Nouns: {len(result.ner_results.nouns)} found")
            print(f"  Pronouns: {len(result.ner_results.pronouns)} found")
            print(f"  Entity Types: {len(result.ner_results.named_entities)}")
            for entity_type, entities in result.ner_results.named_entities.items():
                print(f"    {entity_type}: {len(entities)} found")
        
        print("\nURLs found:")
        for url in result.urls[:10]:
            print(f"  - {url}")


if __name__ == "__main__":
    main()

