#!/usr/bin/env python3
"""
Batch processing example for the Document Processing Toolbox.
"""

import sys
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any

# Add the parent directory to the path to import the toolbox
sys.path.insert(0, str(Path(__file__).parent.parent))

from doc_toolbox import DocumentProcessor


def process_single_document(processor: DocumentProcessor, file_path: Path) -> Dict[str, Any]:
    """
    Process a single document file.
    
    Args:
        processor: DocumentProcessor instance
        file_path: Path to the document file
        
    Returns:
        Dictionary containing processing results
    """
    try:
        result = processor.process_document(file_path)
        result['status'] = 'success'
        result['error'] = None
        return result
    except Exception as e:
        return {
            'file_path': str(file_path),
            'status': 'error',
            'error': str(e),
            'text': '',
            'classification': '',
            'structured_data': {},
            'metadata': {}
        }


def batch_process_documents(input_dir: Path, 
                          output_file: Path,
                          file_patterns: List[str] = None,
                          max_workers: int = 4) -> None:
    """
    Process multiple documents in batch.
    
    Args:
        input_dir: Directory containing documents to process
        output_file: File to save results
        file_patterns: List of file patterns to include
        max_workers: Maximum number of parallel workers
    """
    if file_patterns is None:
        file_patterns = ['*.pdf', '*.jpg', '*.jpeg', '*.png', '*.tiff', '*.bmp']
    
    # Find all matching files
    files_to_process = []
    for pattern in file_patterns:
        files_to_process.extend(input_dir.glob(pattern))
        files_to_process.extend(input_dir.glob(f'**/{pattern}'))
    
    if not files_to_process:
        print(f"No files found in {input_dir} matching patterns {file_patterns}")
        return
    
    print(f"Found {len(files_to_process)} files to process")
    
    # Initialize processor
    processor = DocumentProcessor()
    
    # Process files in parallel
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_file = {
            executor.submit(process_single_document, processor, file_path): file_path
            for file_path in files_to_process
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_file):
            file_path = future_to_file[future]
            try:
                result = future.result()
                results.append(result)
                
                status = result['status']
                if status == 'success':
                    print(f"✓ Processed: {file_path.name}")
                else:
                    print(f"✗ Failed: {file_path.name} - {result['error']}")
                    
            except Exception as e:
                print(f"✗ Exception processing {file_path.name}: {e}")
                results.append({
                    'file_path': str(file_path),
                    'status': 'error',
                    'error': str(e),
                    'text': '',
                    'classification': '',
                    'structured_data': {},
                    'metadata': {}
                })
    
    # Save results
    output_data = {
        'summary': {
            'total_files': len(files_to_process),
            'successful': sum(1 for r in results if r['status'] == 'success'),
            'failed': sum(1 for r in results if r['status'] == 'error'),
            'file_patterns': file_patterns
        },
        'results': results
    }
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2, default=str)
    
    print(f"\nBatch processing completed!")
    print(f"Results saved to: {output_file}")
    print(f"Summary: {output_data['summary']['successful']}/{output_data['summary']['total_files']} files processed successfully")


def analyze_batch_results(results_file: Path) -> None:
    """
    Analyze and summarize batch processing results.
    
    Args:
        results_file: Path to the batch processing results file
    """
    if not results_file.exists():
        print(f"Results file not found: {results_file}")
        return
    
    with open(results_file, 'r') as f:
        data = json.load(f)
    
    summary = data['summary']
    results = data['results']
    
    print(f"\nBatch Processing Analysis")
    print("=" * 40)
    print(f"Total files: {summary['total_files']}")
    print(f"Successful: {summary['successful']}")
    print(f"Failed: {summary['failed']}")
    print(f"Success rate: {summary['successful']/summary['total_files']*100:.1f}%")
    
    # Analyze successful results
    successful_results = [r for r in results if r['status'] == 'success']
    
    if successful_results:
        print(f"\nDocument Categories:")
        categories = {}
        for result in successful_results:
            category = result.get('classification', 'unknown')
            categories[category] = categories.get(category, 0) + 1
        
        for category, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
            print(f"  {category}: {count}")
        
        print(f"\nFile Types:")
        file_types = {}
        for result in successful_results:
            file_type = result.get('file_type', 'unknown')
            file_types[file_type] = file_types.get(file_type, 0) + 1
        
        for file_type, count in sorted(file_types.items()):
            print(f"  {file_type}: {count}")
        
        # Text statistics
        total_chars = sum(len(r.get('text', '')) for r in successful_results)
        avg_chars = total_chars / len(successful_results) if successful_results else 0
        
        print(f"\nText Statistics:")
        print(f"  Total characters extracted: {total_chars:,}")
        print(f"  Average characters per document: {avg_chars:.0f}")
    
    # Analyze failures
    failed_results = [r for r in results if r['status'] == 'error']
    
    if failed_results:
        print(f"\nCommon Errors:")
        errors = {}
        for result in failed_results:
            error = result.get('error', 'Unknown error')
            # Extract first 50 characters of error message for grouping
            error_key = error[:50] + '...' if len(error) > 50 else error
            errors[error_key] = errors.get(error_key, 0) + 1
        
        for error, count in sorted(errors.items(), key=lambda x: x[1], reverse=True):
            print(f"  ({count}x) {error}")


def main():
    """Main function demonstrating batch processing."""
    
    print("Document Processing Toolbox - Batch Processing Example")
    print("=" * 55)
    
    # Define input and output paths
    input_dir = Path("sample_documents")
    output_file = Path("batch_results.json")
    
    # Check if input directory exists
    if not input_dir.exists():
        print(f"Input directory {input_dir} does not exist.")
        print("Please create it and add some document files to process.")
        print("Supported file types: PDF, JPG, PNG, TIFF, BMP")
        return
    
    # Run batch processing
    print(f"Starting batch processing of documents in: {input_dir}")
    batch_process_documents(
        input_dir=input_dir,
        output_file=output_file,
        file_patterns=['*.pdf', '*.jpg', '*.jpeg', '*.png', '*.tiff', '*.bmp'],
        max_workers=4
    )
    
    # Analyze results
    if output_file.exists():
        analyze_batch_results(output_file)


if __name__ == "__main__":
    main()
