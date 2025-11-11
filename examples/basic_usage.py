#!/usr/bin/env python3
"""
Basic usage example for the Document Processing Toolbox.
"""

import sys
from pathlib import Path

# Add the parent directory to the path to import the toolbox
sys.path.insert(0, str(Path(__file__).parent.parent))

from doc_toolbox import DocumentProcessor


def main():
    """Demonstrate basic usage of the document processing toolbox."""
    
    # Initialize the processor
    processor = DocumentProcessor()
    
    print("Document Processing Toolbox - Basic Usage Example")
    print("=" * 50)
    
    # Example 1: Process an image file
    print("\n1. Processing an image file:")
    print("-" * 30)
    
    # Note: You'll need to replace this with an actual image file
    image_path = "sample_invoice.jpg"
    
    if Path(image_path).exists():
        try:
            # Extract text from image
            text = processor.extract_text_from_image(image_path)
            print(f"Extracted text from {image_path}:")
            print(text[:200] + "..." if len(text) > 200 else text)
            
            # Classify the document
            category = processor.classify_document(text)
            print(f"\nDocument category: {category}")
            
            # Extract structured data
            structured_data = processor.extract_structured_data(text, 'invoice')
            print(f"\nStructured data: {structured_data}")
            
        except Exception as e:
            print(f"Error processing image: {e}")
    else:
        print(f"Image file {image_path} not found. Skipping image processing.")
    
    # Example 2: Process a PDF file
    print("\n\n2. Processing a PDF file:")
    print("-" * 30)
    
    pdf_path = "sample_document.pdf"
    
    if Path(pdf_path).exists():
        try:
            # Process PDF
            pages = processor.process_pdf(pdf_path)
            print(f"Processed {len(pages)} pages from {pdf_path}")
            
            for i, page in enumerate(pages[:2]):  # Show first 2 pages
                print(f"\nPage {page['page_number']}:")
                print(f"Method: {page['method']}")
                print(f"Text preview: {page['text'][:150]}...")
                
        except Exception as e:
            print(f"Error processing PDF: {e}")
    else:
        print(f"PDF file {pdf_path} not found. Skipping PDF processing.")
    
    # Example 3: Text processing
    print("\n\n3. Text processing example:")
    print("-" * 30)
    
    sample_text = """
    INVOICE #12345
    
    Date: 01/15/2024
    Due Date: 02/15/2024
    
    From:
    ABC Company Inc.
    123 Business St.
    New York, NY 10001
    
    To:
    XYZ Client
    456 Customer Ave.
    Los Angeles, CA 90001
    
    Description        Quantity    Price    Total
    Service A          10          $50.00   $500.00
    Service B          5           $100.00  $500.00
    
    Subtotal:          $1000.00
    Tax (10%):         $100.00
    TOTAL:             $1100.00
    """
    
    # Clean the text
    cleaned_text = processor.clean_text(sample_text)
    print("Original text:")
    print(sample_text)
    print("\nCleaned text:")
    print(cleaned_text)
    
    # Classify the text
    category = processor.classify_document(cleaned_text)
    print(f"\nDocument category: {category}")
    
    # Extract structured data
    structured_data = processor.extract_structured_data(cleaned_text, 'invoice')
    print(f"\nExtracted structured data:")
    for key, value in structured_data.items():
        print(f"  {key}: {value}")
    
    # Example 4: Available categories and templates
    print("\n\n4. Available functionality:")
    print("-" * 30)
    
    print("Available document categories:")
    categories = processor.classifier.get_all_categories()
    for cat in sorted(categories):
        print(f"  - {cat}")
    
    print("\nAvailable extraction templates:")
    templates = processor.extractor.get_available_templates()
    for template in sorted(templates):
        print(f"  - {template}")
    
    print("\nExample completed!")


if __name__ == "__main__":
    main()
