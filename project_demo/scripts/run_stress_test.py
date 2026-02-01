"""
Run stress tests at different load levels.

Tests system performance and measures degradation.
"""

import sys
import json
from pathlib import Path
import asyncio

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.stress import StressTestRunner
from src.evaluation.report import write_json_report


def main():
    """Run stress tests."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run stress tests')
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file path')
    parser.add_argument('--output', type=str, default='outputs/stress_report.json', 
                       help='Output report file')
    
    args = parser.parse_args()
    
    try:
        print("=" * 60)
        print("Stress Test - Log Analysis Pipeline")
        print("=" * 60)
        print("\nThis will test the system at different load levels.")
        print("Load levels are best-effort based on machine capacity.\n")
        
        runner = StressTestRunner(args.config)
        results = asyncio.run(runner.run_all_tests())
        
        # Generate report
        report = runner.generate_report(results)
        
        # Save report
        write_json_report(report, args.output)
        print(f"\nReport saved to: {args.output}")
        
        # Print summary table
        print("\n" + "=" * 60)
        print("Stress Test Summary")
        print("=" * 60)
        print(f"{'Load (logs/s)':<15} {'Throughput':<15} {'Dropped':<10} {'P50 (ms)':<12} {'P95 (ms)':<12} {'P99 (ms)':<12}")
        print("-" * 60)
        
        for result in results:
            load = result['load_level']
            throughput = result['throughput_logs_per_sec']
            dropped = result['dropped_logs']
            p50 = result['latency'].get('p50', 0) * 1000
            p95 = result['latency'].get('p95', 0) * 1000
            p99 = result['latency'].get('p99', 0) * 1000
            
            print(f"{load:<15} {throughput:<15.1f} {dropped:<10} {p50:<12.2f} {p95:<12.2f} {p99:<12.2f}")
        
        print("=" * 60)
        
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("\nPlease train the model first:")
        print("  python scripts/train_model.py")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nStress test interrupted.")
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
