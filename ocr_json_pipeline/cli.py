import argparse
from pathlib import Path
from .pipeline import OCRPipeline
from .postprocess import save_json, to_json


def main():
    parser = argparse.ArgumentParser(description="OCR Pipeline using Florence-2")
    parser.add_argument("input", help="Input image or directory")
    parser.add_argument("-o", "--output", help="Output JSON file or directory")
    parser.add_argument("--model", default="microsoft/Florence-2-base",
                        choices=["microsoft/Florence-2-base", "microsoft/Florence-2-large"],
                        help="Model to use")
    parser.add_argument("--no-regions", action="store_true", help="Skip region extraction")
    parser.add_argument("--no-kv", action="store_true", help="Skip key-value extraction")
    parser.add_argument("--no-tables", action="store_true", help="Skip table extraction")
    parser.add_argument("--max-size", type=int, default=1024, help="Max image dimension")
    
    args = parser.parse_args()
    
    pipeline = OCRPipeline(model_name=args.model)
    
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single image
        result = pipeline.process_image(
            input_path,
            extract_regions=not args.no_regions,
            extract_kv=not args.no_kv,
            extract_table=not args.no_tables,
            max_image_size=args.max_size
        )
        
        if args.output:
            save_json(result, args.output)
            print(f"Saved to {args.output}")
        else:
            print(to_json(result))
    
    elif input_path.is_dir():
        # Batch process directory
        images = list(input_path.glob("*.png")) + \
                 list(input_path.glob("*.jpg")) + \
                 list(input_path.glob("*.jpeg"))
        
        output_dir = Path(args.output) if args.output else input_path / "ocr_output"
        
        results = pipeline.process_batch(
            images,
            output_dir=output_dir,
            extract_regions=not args.no_regions,
            extract_kv=not args.no_kv,
            extract_table=not args.no_tables,
            max_image_size=args.max_size
        )
        
        print(f"Processed {len(results)} images. Output saved to {output_dir}")
    
    else:
        print(f"Error: {input_path} not found")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())