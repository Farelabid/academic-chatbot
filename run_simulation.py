"""
Runner script untuk menjalankan simulasi logging
Untuk menghasilkan data faktual yang akan digunakan di Bab 3 skripsi
"""

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from simulation_logger import SimulationLogger

def run_full_simulation():
    """Run full simulation with detailed logging"""
    print("="*60)
    print("SIMULASI LOGGING CHATBOT AKADEMIK INFORMATIKA UPN YOGYAKARTA")
    print("="*60)
    print()
    
    # Initialize logger
    logger = SimulationLogger()
    
    # Check if components can be initialized
    try:
        print("Checking system readiness...")
        
        # Check if data directory exists
        if not os.path.exists(logger.doc_store.DATA_DIR if hasattr(logger, 'doc_store') else 'data'):
            print("❌ Data directory not found. Please ensure PDF files are in the 'data' folder.")
            return
        
        # Check for PDF files
        data_dir = Path('data')
        if data_dir.exists():
            pdf_files = list(data_dir.glob('*.pdf'))
            if not pdf_files:
                print("❌ No PDF files found in data directory.")
                return
            else:
                print(f"✅ Found {len(pdf_files)} PDF files")
                for pdf in pdf_files:
                    print(f"   - {pdf.name}")
        
        print()
        print("Starting simulation with detailed logging...")
        print("This will generate factual data for Bab 3 simulation section.")
        print()
        
        # Run simulation for different numbers of test cases
        test_case_options = [3, 5, 10]
        
        print("Available options:")
        for i, num in enumerate(test_case_options, 1):
            print(f"{i}. Run simulation for {num} test cases")
        print("4. Run simulation for all available test cases")
        
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == "1":
            num_cases = 3
        elif choice == "2":
            num_cases = 5
        elif choice == "3":
            num_cases = 10
        elif choice == "4":
            num_cases = None  # All cases
        else:
            print("Invalid choice. Using default (5 test cases).")
            num_cases = 5
        
        print(f"\nRunning simulation for {num_cases if num_cases else 'all'} test cases...")
        print("This may take several minutes...")
        print()
        
        # Run the simulation
        if num_cases:
            logger.run_simulation_for_test_cases(max_cases=num_cases)
        else:
            logger.run_simulation_for_test_cases()
        
        print()
        print("="*60)
        print("SIMULATION COMPLETED SUCCESSFULLY!")
        print("="*60)
        print()
        print("Generated files:")
        print(f"📁 Simulation directory: {logger.simulation_dir}")
        print("📄 latest_simulation.json - Complete simulation data")
        print("📄 latest_simulation_report.md - Human-readable report")
        print()
        print("These files contain:")
        print("✅ Actual document chunking statistics")
        print("✅ Real BM25 scoring calculations")
        print("✅ Actual semantic embedding similarities")
        print("✅ Factual hybrid retrieval combinations")
        print("✅ Real response generation metrics")
        print("✅ Processing time measurements")
        print()
        print("You can now use this factual data in your Bab 3 simulation section!")
        
    except Exception as e:
        print(f"❌ Error during simulation: {e}")
        print("Please check your setup and try again.")
        import traceback
        traceback.print_exc()

def quick_simulation():
    """Run a quick simulation with minimal test cases"""
    print("Running quick simulation (3 test cases)...")
    logger = SimulationLogger()
    logger.run_simulation_for_test_cases(max_cases=3)
    print("Quick simulation completed!")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        quick_simulation()
    else:
        run_full_simulation()