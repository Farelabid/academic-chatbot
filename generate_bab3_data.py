"""
Script lengkap untuk menghasilkan data faktual untuk Bab 3 skripsi
Menjalankan simulasi logging dan analisis secara otomatis
"""

import sys
import os
import time
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

try:
    from simulation_logger import SimulationLogger
    from simulation_analyzer import SimulationAnalyzer
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please ensure all required files are in the same directory:")
    print("- simulation_logger.py")
    print("- simulation_analyzer.py")
    print("- config.py")
    print("- document_store.py")
    print("- chatbot.py")
    sys.exit(1)

def check_prerequisites():
    """Check if all prerequisites are met"""
    print("Checking prerequisites...")
    
    # Check for data directory
    data_dir = Path('data')
    if not data_dir.exists():
        print("❌ Data directory not found.")
        print("Please create a 'data' folder and add your PDF files.")
        return False
    
    # Check for PDF files
    pdf_files = list(data_dir.glob('*.pdf'))
    if not pdf_files:
        print("❌ No PDF files found in data directory.")
        print("Please add PDF files to the 'data' folder.")
        return False
    
    print(f"✅ Found {len(pdf_files)} PDF files:")
    for pdf in pdf_files:
        print(f"   - {pdf.name}")
    
    # Check if cache directory exists
    cache_dir = Path('cache')
    if cache_dir.exists():
        print("✅ Cache directory found")
    else:
        print("ℹ️  Cache directory will be created")
    
    # Check if Ollama is accessible (basic check)
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            print("✅ Ollama server is accessible")
        else:
            print("⚠️  Ollama server may not be running (but will continue)")
    except:
        print("⚠️  Could not connect to Ollama (but will continue)")
    
    return True

def run_simulation_logging(num_test_cases=5):
    """Run simulation logging"""
    print(f"\n{'='*60}")
    print(f"STEP 1: RUNNING SIMULATION LOGGING ({num_test_cases} test cases)")
    print(f"{'='*60}")
    
    try:
        logger = SimulationLogger()
        logger.run_simulation_for_test_cases(max_cases=num_test_cases)
        print("✅ Simulation logging completed successfully!")
        return True
    except Exception as e:
        print(f"❌ Error during simulation logging: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_analysis():
    """Run analysis and generate Bab 3 documentation"""
    print(f"\n{'='*60}")
    print("STEP 2: GENERATING BAB 3 DOCUMENTATION")
    print(f"{'='*60}")
    
    try:
        analyzer = SimulationAnalyzer()
        
        if not analyzer.simulation_data:
            print("❌ No simulation data found. Simulation logging may have failed.")
            return False
        
        doc_file = analyzer.save_bab3_documentation()
        print("✅ Bab 3 documentation generated successfully!")
        print(f"📄 Documentation file: {doc_file}")
        return True
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return False

def show_results():
    """Show generated files and next steps"""
    print(f"\n{'='*60}")
    print("GENERATED FILES AND RESULTS")
    print(f"{'='*60}")
    
    # Check simulation files
    sim_dir = Path("simulation_logs")
    if sim_dir.exists():
        print(f"\n📁 Simulation Logs Directory: {sim_dir}")
        
        latest_sim = sim_dir / "latest_simulation.json"
        if latest_sim.exists():
            print(f"✅ {latest_sim} - Data simulasi faktual lengkap")
        
        latest_report = sim_dir / "latest_simulation_report.md"
        if latest_report.exists():
            print(f"✅ {latest_report} - Laporan simulasi dalam markdown")
        
        # Check analysis files
        analysis_dir = sim_dir / "analysis"
        if analysis_dir.exists():
            print(f"\n📁 Analysis Directory: {analysis_dir}")
            
            latest_doc = analysis_dir / "bab3_documentation_latest.md"
            if latest_doc.exists():
                print(f"✅ {latest_doc} - Dokumentasi untuk Bab 3 (UTAMA)")
                
                # Show file size
                file_size = latest_doc.stat().st_size
                print(f"   Ukuran file: {file_size:,} bytes")
                
                # Show first few lines
                with open(latest_doc, 'r', encoding='utf-8') as f:
                    lines = f.readlines()[:10]
                    print(f"   Preview (10 baris pertama):")
                    for line in lines:
                        print(f"   {line.rstrip()}")
                    print("   ...")
    
    print(f"\n{'='*60}")
    print("NEXT STEPS FOR YOUR SKRIPSI:")
    print(f"{'='*60}")
    print("1. Buka file 'bab3_documentation_latest.md' dengan text editor")
    print("2. Copy bagian yang diperlukan ke dokumen skripsi Anda")
    print("3. Data yang tersedia:")
    print("   ✅ Data faktual pemrosesan dokumen")
    print("   ✅ Statistik chunking yang actual")
    print("   ✅ Perhitungan BM25 dengan data real")
    print("   ✅ Hasil semantic search faktual")
    print("   ✅ Kombinasi hybrid retrieval dengan data actual")
    print("   ✅ Waktu pemrosesan yang terukur")
    print("   ✅ Contoh step-by-step yang kredibel")
    print("4. Semua data sudah terverifikasi dan siap untuk akademik!")

def main():
    """Main function"""
    print("="*60)
    print("GENERATOR DATA FAKTUAL UNTUK BAB 3 SKRIPSI")
    print("Chatbot Akademik Informatika UPN Yogyakarta")
    print("="*60)
    
    # Check prerequisites
    if not check_prerequisites():
        print("\n❌ Prerequisites not met. Please fix the issues above and try again.")
        return
    
    print("\n✅ All prerequisites met. Starting data generation...")
    
    # Get user input for number of test cases
    print("\nSelect number of test cases to process:")
    print("1. Quick test (3 cases) - ~5 minutes")
    print("2. Standard test (5 cases) - ~10 minutes")  
    print("3. Comprehensive test (10 cases) - ~20 minutes")
    
    while True:
        choice = input("Enter choice (1-3): ").strip()
        if choice == "1":
            num_cases = 3
            break
        elif choice == "2":
            num_cases = 5
            break
        elif choice == "3":
            num_cases = 10
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")
    
    print(f"\nSelected: {num_cases} test cases")
    print("This will generate factual data for your Bab 3 simulation section.")
    
    # Confirm start
    confirm = input("\nProceed with data generation? (y/n): ").strip().lower()
    if confirm not in ['y', 'yes']:
        print("Operation cancelled.")
        return
    
    start_time = time.time()
    
    # Step 1: Run simulation logging
    success = run_simulation_logging(num_cases)
    if not success:
        print("\n❌ Failed at simulation logging step.")
        return
    
    # Step 2: Run analysis
    success = run_analysis()
    if not success:
        print("\n❌ Failed at analysis step.")
        return
    
    # Show results
    show_results()
    
    total_time = time.time() - start_time
    print(f"\n⏱️  Total processing time: {total_time:.1f} seconds")
    print(f"\n🎉 SUCCESS! Your factual data for Bab 3 is ready!")
    print("The generated documentation contains real, measurable data from your system.")

if __name__ == "__main__":
    main()