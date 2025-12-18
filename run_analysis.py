"""
Simplified runner script for quick execution
"""
import subprocess
import sys
import os

def install_dependencies():
    """Install required packages"""
    print("Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Dependencies installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies: {e}")
        print("Please install packages manually: pip install -r requirements.txt")

def run_project():
    """Run the main project"""
    print("\nRunning Air Quality Monitoring Network Analysis...")
    print("="*50)
    
    # Check if main.py exists
    if not os.path.exists("main.py"):
        print("Error: main.py not found!")
        return False
    
    try:
        # Import and run main
        from main import main
        results = main()
        return True
    except Exception as e:
        print(f"Error running project: {e}")
        return False

def setup_project():
    """Setup project structure"""
    print("Setting up project structure...")
    
    # Create directories
    dirs = [
        "data/raw", "data/processed", "data/output",
        "results/maps", "results/interactive", "results/reports",
        "src"
    ]
    
    for directory in dirs:
        os.makedirs(directory, exist_ok=True)
        print(f"  Created: {directory}")
    
    print("\nProject structure created successfully!")

if __name__ == "__main__":
    print("Air Quality Monitoring GIS Project")
    print("="*40)
    
    # Ask user what to do
    print("\nOptions:")
    print("1. Install dependencies")
    print("2. Setup project structure")
    print("3. Run analysis")
    print("4. Do everything")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == "1":
        install_dependencies()
    elif choice == "2":
        setup_project()
    elif choice == "3":
        success = run_project()
        if not success:
            print("\n⚠️  Please run option 2 first to setup project structure.")
    elif choice == "4":
        setup_project()
        install_dependencies()
        run_project()
    else:
        print("Invalid choice!")