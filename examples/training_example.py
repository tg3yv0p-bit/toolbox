#!/usr/bin/env python3
"""
Training example for the Document Processing Toolbox.
Demonstrates how to train custom classification models.
"""

import sys
import json
from pathlib import Path

# Add the parent directory to the path to import the toolbox
sys.path.insert(0, str(Path(__file__).parent.parent))

from doc_toolbox import DocumentProcessor


def create_sample_training_data():
    """Create sample training data for demonstration."""
    
    training_data = {
        'texts': [
            # Invoice examples
            """
            INVOICE #12345
            Date: 01/15/2024
            Due Date: 02/15/2024
            
            From: ABC Company Inc.
            To: XYZ Client
            
            Items:
            Service A - $500.00
            Service B - $500.00
            
            TOTAL: $1000.00
            """,
            
            """
            BILL #67890
            Invoice Date: 02/01/2024
            Payment Due: 03/01/2024
            
            Vendor: Tech Solutions LLC
            Customer: Global Corp
            
            Description: Software License
            Amount Due: $2500.00
            """,
            
            # Receipt examples
            """
            RECEIPT #98765
            Date: 01/20/2024
            Store: SuperMart
            
            Items:
            Groceries - $45.67
            Electronics - $199.99
            
            Total: $245.66
            Paid by: Credit Card
            """,
            
            """
            TRANSACTION RECEIPT
            Purchase Date: 02/10/2024
            Merchant: Coffee House
            
            Amount: $12.50
            Payment Method: Debit Card
            """,
            
            # Contract examples
            """
            SERVICE AGREEMENT
            Contract Number: CT-2024-001
            Effective Date: January 1, 2024
            
            Party A: Innovatech Solutions
            Party B: Data Analytics Corp
            
            This agreement is between Innovatech Solutions and Data Analytics Corp
            for the provision of consulting services.
            """,
            
            """
            EMPLOYMENT CONTRACT
            Agreement ID: EMP-2024-042
            Date of Agreement: February 15, 2024
            
            Between: Tech Company Inc. and John Doe
            
            Terms of employment for the position of Senior Developer.
            """,
            
            # Form examples
            """
            APPLICATION FORM
            Name: Jane Smith
            Email: jane.smith@email.com
            Phone: (555) 123-4567
            Address: 123 Main St, Anytown, USA
            
            Date: 02/20/2024
            Signature: ___________________
            """,
            
            """
            REGISTRATION FORM
            Full Name: Robert Johnson
            Email: robert.j@company.com
            Telephone: (555) 987-6543
            Address: 456 Oak Ave, Sometown, USA
            
            Please complete all fields.
            """,
            
            # Report examples
            """
            QUARTERLY REPORT
            Analysis Period: Q1 2024
            
            Executive Summary:
            This report provides analysis of Q1 2024 performance.
            
            Key Findings:
            - Revenue increased by 15%
            - Customer satisfaction improved
            - Operational efficiency enhanced
            
            Recommendations:
            Continue current strategy with minor adjustments.
            """,
            
            """
            FINANCIAL ANALYSIS REPORT
            Report Date: February 28, 2024
            
            Summary:
            Comprehensive analysis of financial performance.
            
            Conclusion:
            Positive outlook with growth opportunities.
            """
        ],
        'labels': [
            'invoice', 'invoice', 'receipt', 'receipt',
            'contract', 'contract', 'form', 'form', 
            'report', 'report'
        ]
    }
    
    return training_data


def train_custom_classifier():
    """Train a custom document classifier."""
    
    print("Training Custom Document Classifier")
    print("=" * 40)
    
    # Create sample training data
    training_data = create_sample_training_data()
    
    print(f"Training with {len(training_data['texts'])} documents")
    print(f"Categories: {set(training_data['labels'])}")
    
    # Initialize processor
    processor = DocumentProcessor()
    
    # Train the classifier
    try:
        results = processor.classifier.train(
            texts=training_data['texts'],
            labels=training_data['labels'],
            test_size=0.3,  # 30% for testing
            save_path="custom_classifier.pkl"
        )
        
        print(f"\nTraining Results:")
        print(f"Accuracy: {results['accuracy']:.3f}")
        print(f"Training samples: {results['training_samples']}")
        print(f"Test samples: {results['test_samples']}")
        print(f"Classes: {results['classes']}")
        
        # Show detailed classification report
        if 'classification_report' in results:
            report = results['classification_report']
            print(f"\nDetailed Report:")
            for class_name in results['classes']:
                if class_name in report:
                    metrics = report[class_name]
                    print(f"\n{class_name.upper()}:")
                    print(f"  Precision: {metrics.get('precision', 0):.3f}")
                    print(f"  Recall: {metrics.get('recall', 0):.3f}")
                    print(f"  F1-score: {metrics.get('f1-score', 0):.3f}")
        
        # Test the trained classifier
        print(f"\nTesting Trained Classifier:")
        print("-" * 30)
        
        test_documents = [
            """
            INVOICE #99999
            Date: 03/01/2024
            Total Amount: $750.00
            Due Date: 04/01/2024
            """,
            
            """
            RECEIPT
            Store: Book Store
            Total: $29.99
            Payment: Cash
            Date: 03/05/2024
            """,
            
            """
            SERVICE CONTRACT
            Between Company A and Company B
            Effective: March 1, 2024
            Terms: 12 months
            """
        ]
        
        for i, doc in enumerate(test_documents, 1):
            # Test with different methods
            keyword_result = processor.classifier.classify(doc, method='keyword')
            ml_result = processor.classifier.classify(doc, method='ml')
            hybrid_result = processor.classifier.classify(doc, method='hybrid')
            
            print(f"\nTest Document {i}:")
            print(f"  Keyword method: {keyword_result}")
            print(f"  ML method: {ml_result}")
            print(f"  Hybrid method: {hybrid_result}")
            
            # Show probabilities if available
            if processor.classifier.model is not None:
                probabilities = processor.classifier.predict_proba(doc)
                if probabilities:
                    print("  Probabilities:")
                    for cat, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
                        print(f"    {cat}: {prob:.3f}")
        
        return True
        
    except Exception as e:
        print(f"Error training classifier: {e}")
        return False


def create_custom_extraction_template():
    """Create and demonstrate custom extraction templates."""
    
    print(f"\nCreating Custom Extraction Template")
    print("=" * 40)
    
    # Initialize processor
    processor = DocumentProcessor()
    
    # Create a custom template for purchase orders
    purchase_order_template = {
        'po_number': [
            r'(?i)purchase\s+order\s*(?:#|number|no\.?)\s*[:#]?\s*([A-Z0-9-]+)',
            r'(?i)P\.?O\.?\s*(?:#|number|no\.?)\s*[:#]?\s*([A-Z0-9-]+)'
        ],
        'order_date': [
            r'(?i)order\s+date\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            r'(?i)date\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
        ],
        'supplier': [
            r'(?i)(?:supplier|vendor|from)[:]\s*([^\n]+)',
            r'(?i)sold\s+to[:]\s*([^\n]+)'
        ],
        'ship_to': [
            r'(?i)(?:ship\s+to|deliver\s+to)[:]\s*([^\n]+)'
        ],
        'total_amount': [
            r'(?i)(?:total|grand\s+total|order\s+total)\s*[:$]?\s*\$?\s*([\d,]+\.?\d*)'
        ],
        'shipping_method': [
            r'(?i)(?:shipping|delivery)\s+(?:method|mode)\s*[:]\s*([^\n]+)',
            r'(?i)(?:ship\s+via|delivery\s+via)\s*[:]\s*([^\n]+)'
        ]
    }
    
    # Add the custom template
    processor.extractor.add_template('purchase_order', purchase_order_template)
    
    print("Added custom 'purchase_order' template")
    
    # Test the custom template
    sample_po = """
    PURCHASE ORDER #PO-2024-12345
    
    Order Date: 03/10/2024
    Supplier: Office Supplies Inc.
    123 Supply Street
    Supplier City, SC 12345
    
    Ship To:
    Acme Corporation
    456 Business Blvd
    Customer City, CC 67890
    
    Items:
    Paper Reams - 50 units @ $10.00 = $500.00
    Pens - 100 units @ $1.50 = $150.00
    
    Subtotal: $650.00
    Tax: $52.00
    Shipping: $25.00
    
    Order Total: $727.00
    
    Shipping Method: Ground Delivery
    """
    
    # Extract using custom template
    extracted_data = processor.extractor.extract(sample_po, 'purchase_order')
    
    print(f"\nExtracted data using custom template:")
    for field, value in extracted_data.items():
        print(f"  {field}: {value}")
    
    # Save the custom template
    processor.extractor.save_template('purchase_order', 'custom_po_template.json')
    print(f"\nCustom template saved to: custom_po_template.json")


def main():
    """Main function demonstrating training capabilities."""
    
    print("Document Processing Toolbox - Training Example")
    print("=" * 50)
    
    # Train custom classifier
    success = train_custom_classifier()
    
    if success:
        print(f"\n✓ Training completed successfully!")
    else:
        print(f"\n✗ Training failed!")
        return
    
    # Create custom extraction template
    create_custom_extraction_template()
    
    print(f"\n" + "=" * 50)
    print("Training example completed!")
    print("\nNext steps:")
    print("1. Use the trained model for document classification")
    print("2. Add more training data for better accuracy")
    print("3. Create custom templates for specific document types")
    print("4. Integrate with your document processing pipeline")


if __name__ == "__main__":
    main()