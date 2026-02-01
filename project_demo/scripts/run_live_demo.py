"""
Run live demo pipeline.

Starts the pipeline that processes logs continuously and updates metrics.
"""

import sys
from pathlib import Path
import asyncio

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.app import Pipeline


def main():
    """Run live demo."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run live log analysis pipeline')
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file path')
    
    args = parser.parse_args()
    
    try:
        pipeline = Pipeline(args.config)
        print("=" * 60)
        print("Live Demo - Log Analysis and Anomaly Detection")
        print("=" * 60)
        print("\nPipeline is running. Press Ctrl+C to stop.")
        print("\nTo view the dashboard, run in another terminal:")
        print("  streamlit run src/monitoring/dashboard.py")
        print("\n" + "=" * 60 + "\n")
        
        asyncio.run(pipeline.run())
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("\nPlease train the model first:")
        print("  python scripts/train_model.py")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nPipeline stopped.")
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
