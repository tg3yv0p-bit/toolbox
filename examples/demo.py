#!/usr/bin/env python3
"""
Demo script to showcase the Document Processing Toolbox capabilities.
This script creates sample data and demonstrates core functionality without
requiring external files.
"""

import sys
from pathlib import Path

# Add the parent directory to the path to import the toolbox
sys.path.insert(0, str(Path(__file__).parent.parent))

from doc_toolbox import DocumentProcessor


def demo_text_processing():
    """Demonstrate text processing capabilities."""
    print("🔤 TEXT PROCESSING DEMO")
    print("=" * 40)
    
    processor = DocumentProcessor()
    
    # Sample text with noise
    noisy_text = """
    INVOICE #12345
    
    Date: 01/15/2024
    Due Date: 02/15/2024
    
    From: ABC Company Inc.
    To: XYZ Client
    
    Description        Quantity    Price    Total
    Service A          10          $50.00   $500.00
    Service B          5           $100.00  $500.00
    
    Subtotal:          $1000.00
    Tax (10%):         $100.00
    TOTAL:             $1100.00
    """
    
    print("Original text:")
    print(noisy_text)
    
    # Clean text
    cleaned_text = processor.clean_text(noisy_text)
    print("\nCleaned text:")
    print(cleaned_text)
    
    # Classify document
    category = processor.classify_document(cleaned_text)
    print(f"\n📋 Document classification: {category}")
    
    # Extract structured data
    structured_data = processor.extract_structured_data(cleaned_text, 'invoice')
    print(f"\n📊 Extracted structured data:")
    for key, value in structured_data.items():
        if value:
            print(f"  {key}: {value}")
    
    # Extract metadata
    metadata = processor.text.extract_metadata(cleaned_text)
    print(f"\n📈 Text metadata:")
    print(f"  Character count: {metadata['character_count']}")
    print(f"  Word count: {metadata['word_count']}")
    print(f"  Sentence count: {metadata['sentence_count']}")
    print(f"  Dates found: {metadata['dates']}")
    
    return cleaned_text


def demo_classification():
    """Demonstrate document classification."""
    print("\n\n🏷️  CLASSIFICATION DEMO")
    print("=" * 40)
    
    processor = DocumentProcessor()
    
    # Test different document types
    test_documents = {
        "Invoice": """
        INVOICE #INV-001
        Date: 01/15/2024
        Total Amount: $1500.00
        Due Date: 02/15/2024
        Bill To: Customer Name
        """,
        
        "Receipt": """
        RECEIPT #R-123
        Date: 01/20/2024
        Store: SuperMart
        Total: $45.67
        Payment: Credit Card
        """,
        
        "Contract": """
        SERVICE AGREEMENT
        Contract Number: CT-2024-001
        Effective Date: January 1, 2024
        Between Company A and Company B
        Terms and conditions apply
        """,
        
        "Form": """
        APPLICATION FORM
        Name: John Doe
        Email: john.doe@email.com
        Phone: (555) 123-4567
        Address: 123 Main St
        Date: 01/25/2024
        """,
        
        "Report": """
        QUARTERLY REPORT
        Analysis Period: Q1 2024
        Executive Summary:
        This report provides analysis of quarterly performance.
        Key findings and recommendations included.
        """
    }
    
    print("Testing document classification:")
    print("-" * 30)
    
    for doc_type, content in test_documents.items():
        # Test all classification methods
        keyword_result = processor.classifier.classify(content, method='keyword')
        hybrid_result = processor.classifier.classify(content, method='hybrid')
        
        print(f"\nDocument: {doc_type}")
        print(f"  Expected: {doc_type.lower()}")
        print(f"  Keyword:  {keyword_result}")
        print(f"  Hybrid:    {hybrid_result}")
        
        # Show confidence if available
        if processor.classifier.model is not None:
            try:
                probabilities = processor.classifier.predict_proba(content)
                if probabilities:
                    top_category = max(probabilities.items(), key=lambda x: x[1])
                    print(f"  Confidence: {top_category[1]:.3f}")
            except:
                pass


def demo_extraction_templates():
    """Demonstrate different extraction templates."""
    print("\n\n📋 EXTRACTION TEMPLATES DEMO")
    print("=" * 40)
    
    processor = DocumentProcessor()
    
    # Test different templates
    templates = {
        "Invoice": """
        INVOICE #12345
        Date: 01/15/2024
        Due Date: 02/15/2024
        From: ABC Company Inc.
        To: XYZ Client
        Total Amount: $1500.00
        """,
        
        "Receipt": """
        RECEIPT #98765
        Date: 01/20/2024
        Store: SuperMart
        Total: $245.66
        Paid by: Credit Card
        """,
        
        "Form": """
        Name: Jane Smith
        Email: jane.smith@email.com
        Phone: (555) 123-4567
        Address: 123 Main St, Anytown, USA
        Date: 02/20/2024
        """,
        
        "Contract": """
        SERVICE AGREEMENT
        Contract Number: CT-2024-001
        Effective Date: January 1, 2024
        Party A: Innovatech Solutions
        Party B: Data Analytics Corp
        Termination Date: December 31, 2024
        """
    }
    
    print("Testing extraction templates:")
    print("-" * 30)
    
    for template_name, content in templates.items():
        template_key = template_name.lower()
        if template_key == "contract":
            template_key = "contract"  # Use the correct template key
        
        extracted_data = processor.extractor.extract(content, template_key)
        
        print(f"\n{template_name} Template:")
        for field, value in extracted_data.items():
            if value:
                print(f"  {field}: {value}")


def demo_available_features():
    """Show available features and categories."""
    print("\n\n🔧 AVAILABLE FEATURES")
    print("=" * 40)
    
    processor = DocumentProcessor()
    
    print("Available document categories:")
    categories = processor.classifier.get_all_categories()
    for cat in sorted(categories):
        keywords = processor.classifier.get_category_keywords(cat)
        print(f"  • {cat}: {', '.join(keywords[:3])}...")
    
    print(f"\nAvailable extraction templates:")
    templates = processor.extractor.get_available_templates()
    for template in sorted(templates):
        print(f"  • {template}")
    
    print(f"\nOCR languages available:")
    try:
        languages = processor.ocr.get_available_languages()
        print(f"  • {', '.join(languages[:10])}{'...' if len(languages) > 10 else ''}")
    except:
        print("  • eng (default - Tesseract not available)")
    
    print(f"\nTesseract available:")
    tesseract_available = processor.ocr.is_tesseract_available()
    print(f"  • {'✓ Yes' if tesseract_available else '✗ No (install Tesseract for OCR)'}")


def main():
    """Run the complete demo."""
    print("🎯 DOCUMENT PROCESSING TOOLBOX DEMO")
    print("=" * 50)
    print("This demo showcases the core capabilities of the toolbox")
    print("without requiring external document files.\n")
    
    try:
        # Run all demos
        demo_text_processing()
        demo_classification()
        demo_extraction_templates()
        demo_available_features()
        
        print(f"\n\n🎉 DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print("The Document Processing Toolbox is ready to use!")
        print("\nNext steps:")
        print("1. Install external dependencies (Tesseract OCR, spaCy models)")
        print("2. Try processing your own documents")
        print("3. Use the CLI: doc-toolbox --help")
        print("4. Check examples/ for more advanced usage")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        print("This might be due to missing dependencies.")
        print("Install with: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
