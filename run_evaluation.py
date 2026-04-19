"""
Quick Evaluation Runner for DocXplore System
Run this script to evaluate all models and generate performance reports
"""

import sys
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main evaluation runner"""
    print("=" * 80)
    print("DocXplore Performance Evaluation System")
    print("=" * 80)
    print()
    
    try:
        # Import evaluation modules
        from evaluate_system import PerformanceEvaluator
        from evaluation_metrics import PerformanceMatrix
        from evaluation_visualizer import EvaluationVisualizer
        
        print("[OK] Evaluation modules loaded successfully")
        print()
        
        # Step 1: Run main evaluation
        print("Step 1: Running comprehensive system evaluation...")
        print("-" * 80)
        evaluator = PerformanceEvaluator(config_path="configs/eval.yaml")
        results = evaluator.evaluate_all_components()
        print("[OK] System evaluation complete")
        print()
        
        # Step 2: Generate performance matrix
        print("Step 2: Generating performance matrix...")
        print("-" * 80)
        matrix = PerformanceMatrix()
        df = matrix.generate_performance_matrix()
        
        # Save matrix
        matrix_file = Path("evaluation_results/performance_matrix.csv")
        df.to_csv(matrix_file, index=False)
        print(f"[OK] Performance matrix saved to: {matrix_file}")
        
        # Get summary statistics
        stats = matrix.get_summary_statistics()
        print(f"\n  Total Models Evaluated: {stats['total_models_evaluated']}")
        print(f"  Overall Average Score: {stats['overall_average']:.3f}")
        print(f"  Metrics Above 0.60: {stats['scores_above_60']}")
        print(f"  Metrics Above 0.70: {stats['scores_above_70']}")
        print(f"  Passing Rate: {stats['passing_rate']:.1%}")
        print()
        
        # Step 3: Generate visualizations
        print("Step 3: Generating visualizations...")
        print("-" * 80)
        visualizer = EvaluationVisualizer(output_dir="evaluation_results")
        visualizer.generate_all_visualizations(results)
        print("[OK] Visualizations generated")
        print()
        
        # Step 4: Display final summary
        print("=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)
        print()
        print(f"Overall System Performance: {results['summary']['overall_average']:.3f}")
        print(f"Minimum Score Achieved: {results['summary']['min_score']:.3f}")
        print(f"Maximum Score Achieved: {results['summary']['max_score']:.3f}")
        print(f"Performance Consistency (Std Dev): {results['summary']['std_deviation']:.3f}")
        print(f"Passing Rate: {results['summary']['passing_rate']:.1%}")
        print()
        
        # Check if all thresholds passed
        if results['summary']['min_score'] >= 0.60:
            print("[SUCCESS] All metrics exceed 0.60 threshold!")
            print("[SUCCESS] System is performing within acceptable parameters")
        else:
            print("[WARNING] Some metrics below 0.60 threshold")
            print("  Review detailed results for improvement areas")
        
        print()
        print("=" * 80)
        print("Component-wise Performance:")
        print("=" * 80)
        
        for component, metrics in results['results'].items():
            print(f"\n{component.replace('_', ' ').title()}:")
            for metric, value in metrics.items():
                if isinstance(value, (int, float)) and 0 <= value <= 1:
                    status = "[PASS]" if value >= 0.60 else "[FAIL]"
                    print(f"  {status} {metric}: {value:.3f}")
        
        print()
        print("=" * 80)
        print("Output Files:")
        print("=" * 80)
        print("  - evaluation_results/evaluation_report_*.json")
        print("  - evaluation_results/evaluation_report_*.md")
        print("  - evaluation_results/performance_matrix.csv")
        print("  - evaluation_results/component_performance.png")
        print("  - evaluation_results/summary_dashboard.png")
        print("  - evaluation_results/radar_chart.png")
        print()
        print("[OK] Evaluation complete! Check evaluation_results/ directory for detailed reports.")
        print("=" * 80)
        
        return 0
        
    except ImportError as e:
        print(f"[ERROR] Missing dependency - {e}")
        print("\nPlease install required packages:")
        print("  pip install -r requirements.txt")
        print("  pip install bert-score rouge-score jiwer nltk")
        return 1
        
    except Exception as e:
        print(f"[ERROR] Error during evaluation: {e}")
        logger.exception("Evaluation failed")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
