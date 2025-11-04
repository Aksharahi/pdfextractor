
import sys
import os
from pathlib import Path


def sanitize_for_console(text: str) -> str:
   
    try:
        return text.encode('ascii', 'ignore').decode('ascii')
    except:
        return ''.join(char for char in text if char.isprintable())


def print_banner():
  
    print("\n" + "="*80)
    print("PDF AI PROCESSOR".center(80))
    print("="*80)
    print("\nAI-Powered PDF Content & Metadata Extractor")
    print("Extracts metadata, content, NER, formatting, URLs, and images")
    print("="*80 + "\n")


def install_dependencies():
    print("\n[STEP 1/3] Installing dependencies...")
    print("-"*80)
    
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("[OK] Dependencies installed successfully")
            return True
        else:
            print("[FAIL] Error installing dependencies:")
            print(result.stderr)
            print("\nTrying manually...")
            print("Run: pip install -r requirements.txt")
            return False
            
    except Exception as e:
        print(f"[WARNING] Could not auto-install: {e}")
        print("Please run manually: pip install -r requirements.txt")
        return False


def install_spacy_model():
    print("\n[STEP 2/3] Installing spaCy model...")
    print("-"*80)
    
    try:
        import spacy
        # Check if already installed
        try:
            nlp = spacy.load('en_core_web_sm')
            print("[OK] spaCy model already installed")
            return True
        except OSError:
            pass
        
        # Try to download
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("[OK] spaCy model installed successfully")
            return True
        else:
            print("[WARNING] Could not auto-install spaCy model")
            print("Please run manually: python -m spacy download en_core_web_sm")
            return False
            
    except ImportError:
        print("[WARNING] spaCy not installed yet")
        return False
    except Exception as e:
        print(f"[WARNING] Error: {e}")
        print("Please run manually: python -m spacy download en_core_web_sm")
        return False


def main():
    import argparse
    
    print_banner()
    
    # Parse arguments
    parser = argparse.ArgumentParser(
        description='AI-Powered PDF Content and Metadata Extractor',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py document.pdf
  python run.py document.pdf -o results.json -f json
  python run.py document.pdf -o results.txt -f text
  python run.py --test          # Run system tests
  python run.py --setup         # Install dependencies
        """
    )
    
    parser.add_argument('pdf_path', nargs='?', help='Path to PDF file to process')
    parser.add_argument('-o', '--output', type=str, help='Output file path')
    parser.add_argument('-f', '--format', type=str, choices=['json', 'text'], default='json',
                       help='Output format (json or text)')
    parser.add_argument('--test', action='store_true', help='Run system tests')
    parser.add_argument('--setup', action='store_true', help='Install dependencies and setup')
    
    args = parser.parse_args()
    
    # Handle setup mode
    if args.setup:
        print("\n[MODE] Setup Mode - Installing dependencies")
        print("="*80)
        install_dependencies()
        install_spacy_model()
        print("\n[OK] Setup complete!")
        print("\nYou can now run:")
        print("  python run.py your_document.pdf")
        return 0
    
    # Handle test mode
    if args.test:
        print("\n[MODE] Test Mode")
        print("="*80)
        try:
            from test_processor import test_system
            success = test_system()
            
            if success:
                print("\n[OK] All tests passed!")
                return 0
            else:
                print("\n[FAIL] Some tests failed")
                return 1
        except ImportError:
            print("[FAIL] test_processor.py not found")
            return 1
    
    # Handle normal PDF processing
    if not args.pdf_path:
        parser.print_help()
        print("\n[INFO] Quick start:")
        print("  python run.py document.pdf")
        print("  python run.py --setup    # First time setup")
        print("  python run.py --test     # Run tests")
        return 1
    
    # Check if PDF exists
    if not os.path.exists(args.pdf_path):
        print(f"[ERROR] PDF file not found: {args.pdf_path}")
        return 1
    
    # Import and run processor
    try:
        from pdf_ai_processor import PDFAIProcessor
        
        # Initialize and process
        processor = PDFAIProcessor()
        result = processor.process_pdf(args.pdf_path)
        
        # Save results
        if args.output:
            processor.save_results(result, args.output, args.format)
        else:
            # Print summary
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
                    sanitized_nouns = [sanitize_for_console(n) for n in result.ner_results.nouns[:50]]
                    nouns_str = ", ".join(sanitized_nouns)
                    if len(result.ner_results.nouns) > 50:
                        nouns_str += f", ... ({len(result.ner_results.nouns)} total)"
                    print(f"  Nouns ({len(result.ner_results.nouns)}): {nouns_str}")
                else:
                    print(f"  Nouns: 0")
                
                if result.ner_results.pronouns:
                    sanitized_pronouns = [sanitize_for_console(p) for p in result.ner_results.pronouns]
                    pronouns_str = ", ".join(sanitized_pronouns)
                    print(f"  Pronouns ({len(result.ner_results.pronouns)}): {pronouns_str}")
                else:
                    print(f"  Pronouns: 0")
                
                if result.ner_results.named_entities:
                    print(f"  Entity Types: {len(result.ner_results.named_entities)}")
                    for entity_type, entities in result.ner_results.named_entities.items():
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
            
            if result.urls:
                print("\nURLs found:")
                for url in result.urls[:10]:
                    print(f"  - {url}")
        
        return 0
        
    except ImportError as e:
        print(f"[ERROR] Could not import PDFAIProcessor: {e}")
        print("[INFO] Running setup first...")
        
        # Try to setup
        if install_dependencies():
            if install_spacy_model():
                print("\n[OK] Setup complete! Retrying...")
                try:
                    from pdf_ai_processor import PDFAIProcessor
                    processor = PDFAIProcessor()
                    result = processor.process_pdf(args.pdf_path)
                    
                    if args.output:
                        processor.save_results(result, args.output, args.format)
                    else:
                        # Print summary
                        print("\n" + "="*80)
                        print("EXTRACTION SUMMARY")
                        print("="*80)
                        print(f"\nTitle: {result.metadata.title}")
                        print(f"Pages: {result.metadata.page_count}")
                        print(f"Layout: {result.formatting.layout_type}")
                        print(f"URLs: {len(result.urls)}")
                        if result.urls:
                            urls_str = ", ".join(result.urls)
                            print(f"URL List: {urls_str}")
                        if result.ner_results.nouns:
                            nouns_str = ", ".join(result.ner_results.nouns[:50])
                            if len(result.ner_results.nouns) > 50:
                                nouns_str += f", ..."
                            print(f"Nouns ({len(result.ner_results.nouns)}): {nouns_str}")
                    
                    return 0
                except Exception as e2:
                    print(f"[ERROR] Processing failed: {e2}")
                    return 1
        
        print("\n[ERROR] Setup failed. Please run manually:")
        print("  pip install -r requirements.txt")
        print("  python -m spacy download en_core_web_sm")
        return 1
    
    except Exception as e:
        print(f"[ERROR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

