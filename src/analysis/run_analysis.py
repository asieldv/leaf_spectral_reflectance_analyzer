from data_loader import DataLoader
from spectral_statistics import SpectralStatistics
import os
import pandas as pd

def main():
    # 1. Load Data
    print("Loading data...")
    loader = DataLoader("resources/images")
    df = loader.load_data()
    
    if df.empty:
        print("No data found!")
        return

    # 2. Setup Statistics Engine
    output_dir = "resources/analysis"
    stats_engine = SpectralStatistics(output_dir)
    
    # 3. Analyze per Day
    days = df['Date'].unique()
    print(f"Found days: {days}")
    
    for day in days:
        print(f"Analyzing {day}...")
        day_df = df[df['Date'] == day]
        
        # Generate Report Content
        report_content = stats_engine.analyze_day(day_df, day)
        
        # Save Report
        # internal analyze_day now sets self.day_output_dir
        report_file = os.path.join(stats_engine.day_output_dir, "report.md")
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_content)
        print(f"Report saved to {report_file}")

    print("Analysis complete.")

if __name__ == "__main__":
    main()
