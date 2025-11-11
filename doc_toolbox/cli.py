"""
Command-line interface for the document processing toolbox.
"""

import click
import json
import logging
from pathlib import Path
from typing import Optional

from .core import DocumentProcessor


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.pass_context
def cli(ctx, verbose):
    """Document Processing Toolbox CLI"""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    ctx.ensure_object(dict)
    ctx.obj['verbose'] = verbose


@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output JSON file path')
@click.option('--preprocess/--no-preprocess', default=True, help='Preprocess images for better OCR')
@click.option('--method', type=click.Choice(['keyword', 'ml', 'hybrid']), default='hybrid', help='Classification method')
@click.option('--template', type=click.Choice(['invoice', 'receipt', 'form', 'contract']), default='invoice', help='Extraction template')
@click.pass_context
def process(ctx, input_file, output, preprocess, method, template):
    """Process a document file completely"""
    try:
        processor = DocumentProcessor()
        
        click.echo(f"Processing document: {input_file}")
        
        # Process the document
        result = processor.process_document(
            input_file,
            preprocess=preprocess,
            extract_metadata=True
        )
        
        # Classify using specified method
        result['classification'] = processor.classifier.classify(result['text'], method)
        
        # Extract structured data
        result['structured_data'] = processor.extractor.extract(result['text'], template)
        
        # Output results
        if output:
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(result, f, indent=2, default=str)
            
            click.echo(f"Results saved to: {output_path}")
        else:
            click.echo(json.dumps(result, indent=2, default=str))
            
    except Exception as e:
        click.echo(f"Error processing document: {str(e)}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('image_file', type=click.Path(exists=True))
@click.option('--language', '-l', default='eng', help='OCR language code')
@click.option('--output', '-o', type=click.Path(), help='Output text file path')
@click.pass_context
def ocr(ctx, image_file, language, output):
    """Extract text from an image using OCR"""
    try:
        processor = DocumentProcessor()
        
        click.echo(f"Extracting text from: {image_file}")
        
        # Extract text
        text = processor.extract_text_from_image(image_file)
        
        # Output results
        if output:
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                f.write(text)
            
            click.echo(f"Text saved to: {output_path}")
        else:
            click.echo("Extracted text:")
            click.echo(text)
            
    except Exception as e:
        click.echo(f"Error extracting text: {str(e)}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('pdf_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output JSON file path')
@click.option('--preprocess/--no-preprocess', default=True, help='Preprocess pages for better OCR')
@click.pass_context
def pdf(ctx, pdf_file, output, preprocess):
    """Process a PDF file and extract content from all pages"""
    try:
        processor = DocumentProcessor()
        
        click.echo(f"Processing PDF: {pdf_file}")
        
        # Process PDF
        pages = processor.process_pdf(pdf_file, preprocess=preprocess)
        
        result = {
            'file_path': str(pdf_file),
            'total_pages': len(pages),
            'pages': pages,
            'full_text': '\n'.join(page.get('text', '') for page in pages)
        }
        
        # Output results
        if output:
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(result, f, indent=2, default=str)
            
            click.echo(f"Results saved to: {output_path}")
        else:
            click.echo(f"Processed {len(pages)} pages")
            click.echo("Full text:")
            click.echo(result['full_text'])
            
    except Exception as e:
        click.echo(f"Error processing PDF: {str(e)}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('text_file', type=click.Path(exists=True))
@click.option('--method', type=click.Choice(['keyword', 'ml', 'hybrid']), default='hybrid', help='Classification method')
@click.pass_context
def classify(ctx, text_file, method):
    """Classify a document based on its content"""
    try:
        processor = DocumentProcessor()
        
        # Read text from file
        with open(text_file, 'r') as f:
            text = f.read()
        
        click.echo(f"Classifying document: {text_file}")
        
        # Classify
        category = processor.classify_document(text)
        
        # Get probabilities if ML model is available
        if processor.classifier.model is not None:
            probabilities = processor.classifier.predict_proba(text)
            click.echo(f"Classification: {category}")
            click.echo("Probabilities:")
            for cat, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
                click.echo(f"  {cat}: {prob:.3f}")
        else:
            click.echo(f"Classification: {category}")
            
    except Exception as e:
        click.echo(f"Error classifying document: {str(e)}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('text_file', type=click.Path(exists=True))
@click.option('--template', type=click.Choice(['invoice', 'receipt', 'form', 'contract']), default='invoice', help='Extraction template')
@click.option('--output', '-o', type=click.Path(), help='Output JSON file path')
@click.pass_context
def extract(ctx, text_file, template, output):
    """Extract structured data from document text"""
    try:
        processor = DocumentProcessor()
        
        # Read text from file
        with open(text_file, 'r') as f:
            text = f.read()
        
        click.echo(f"Extracting data from: {text_file}")
        click.echo(f"Using template: {template}")
        
        # Extract structured data
        data = processor.extract_structured_data(text, template)
        
        # Output results
        if output:
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
            
            click.echo(f"Extracted data saved to: {output_path}")
        else:
            click.echo("Extracted data:")
            click.echo(json.dumps(data, indent=2))
            
    except Exception as e:
        click.echo(f"Error extracting data: {str(e)}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('image_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output image file path')
@click.pass_context
def preprocess(ctx, image_file, output):
    """Preprocess an image for better OCR results"""
    try:
        processor = DocumentProcessor()
        
        click.echo(f"Preprocessing image: {image_file}")
        
        # Preprocess image
        processed_path = processor.preprocess_image(image_file, output)
        
        click.echo(f"Preprocessed image saved to: {processed_path}")
            
    except Exception as e:
        click.echo(f"Error preprocessing image: {str(e)}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('text_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output text file path')
@click.pass_context
def clean(ctx, text_file, output):
    """Clean and normalize extracted text"""
    try:
        processor = DocumentProcessor()
        
        # Read text from file
        with open(text_file, 'r') as f:
            text = f.read()
        
        click.echo(f"Cleaning text from: {text_file}")
        
        # Clean text
        cleaned_text = processor.clean_text(text)
        
        # Output results
        if output:
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                f.write(cleaned_text)
            
            click.echo(f"Cleaned text saved to: {output_path}")
        else:
            click.echo("Cleaned text:")
            click.echo(cleaned_text)
            
    except Exception as e:
        click.echo(f"Error cleaning text: {str(e)}", err=True)
        raise click.Abort()


def main():
    """Main entry point for the CLI"""
    cli()
